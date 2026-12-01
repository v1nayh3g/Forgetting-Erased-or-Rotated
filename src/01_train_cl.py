#!/usr/bin/env python3
"""Train continual-learning ResNet-18 models across 5 regimes x 3 seeds on Split CIFAR-10 & CIFAR-100.

Keeps normalized 32x32 CIFAR tensors (~220 MB) directly in GPU VRAM with exact
per-image GPU RandomCrop(32, padding=4) + RandomHorizontalFlip(0.5), eliminating
Windows single-thread PIL bottlenecks (~20x speedup on RTX 4070).
Strictly leak-free: episodic replay buffers and EWC Fisher matrices use training data ONLY.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import yaml

ROOT = Path(__file__).resolve().parents[1]

# Laptop-safe thermal guardrails (prevents heat soak on thin-chassis RTX 4070)
MAX_GPU_TEMP_C = 73
RESUME_GPU_TEMP_C = 66
BATCH_PACE_EVERY = 6
BATCH_PACE_SLEEP_S = 0.025
BETWEEN_TASK_COOLDOWN_S = 15.0


def _read_gpu_temp_c() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
        return int(out.decode().strip().splitlines()[0])
    except Exception:
        return None


def thermal_guard(tag: str = "") -> None:
    """Pause training cleanly whenever GPU reaches MAX_GPU_TEMP_C until <= RESUME_GPU_TEMP_C."""
    temp = _read_gpu_temp_c()
    if temp is None or temp < MAX_GPU_TEMP_C:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print(f"  [thermal-guard {tag}] GPU at {temp} C (>= {MAX_GPU_TEMP_C} C) -> cooling to <= {RESUME_GPU_TEMP_C} C...", flush=True)
    while temp is not None and temp > RESUME_GPU_TEMP_C:
        time.sleep(5.0)
        temp = _read_gpu_temp_c()
    print(f"  [thermal-guard] Resuming at {temp} C.", flush=True)


def load_config(path: str | Path = ROOT / "configs" / "experiment.yaml") -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    resolved = {}
    for k, rel in cfg["paths"].items():
        p = (ROOT / rel).resolve()
        p.mkdir(parents=True, exist_ok=True)
        resolved[k] = p
    cfg["resolved_paths"] = resolved
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class CIFARResNet18(nn.Module):
    """CIFAR-adapted ResNet-18 (3x3 stem, no initial maxpool) exposing layer2/3/4 pooled features."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        base = torchvision.models.resnet18(weights=None)
        base.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        base.maxpool = nn.Identity()
        base.fc = nn.Linear(512, num_classes)
        self.net = base

    def forward_features(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x = self.net.conv1(x)
        x = self.net.bn1(x)
        x = self.net.relu(x)
        x = self.net.layer1(x)
        f2 = self.net.layer2(x)
        f3 = self.net.layer3(f2)
        f4 = self.net.layer4(f3)

        p2 = F.adaptive_avg_pool2d(f2, 1).flatten(1)  # (B, 128)
        p3 = F.adaptive_avg_pool2d(f3, 1).flatten(1)  # (B, 256)
        p4 = F.adaptive_avg_pool2d(f4, 1).flatten(1)  # (B, 512)
        logits = self.net.fc(p4)
        return logits, {"layer2": p2, "layer3": p3, "layer4": p4}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_features(x)
        return logits


def gpu_augment_cifar(x: torch.Tensor) -> torch.Tensor:
    """Exact per-image RandomCrop(32, padding=4) + RandomHorizontalFlip(p=0.5) on GPU."""
    B, C, H, W = x.shape
    # Horizontal flip
    flip = torch.rand((B, 1, 1, 1), device=x.device) < 0.5
    x = torch.where(flip, x.flip(-1), x)
    # Random crop with 4-pixel zero padding
    pad = 4
    xp = F.pad(x, (pad, pad, pad, pad), mode="constant", value=0.0)
    dy = torch.randint(0, 2 * pad + 1, (B,), device=x.device)
    dx = torch.randint(0, 2 * pad + 1, (B,), device=x.device)
    rows = dy[:, None] + torch.arange(H, device=x.device)[None, :]  # (B, H)
    cols = dx[:, None] + torch.arange(W, device=x.device)[None, :]  # (B, W)
    b_idx = torch.arange(B, device=x.device)[:, None, None]
    # xp: (B, C, H+8, W+8) -> permute to (B, H+8, W+8, C) for fast vectorized gather
    xp_hwc = xp.permute(0, 2, 3, 1)
    cropped = xp_hwc[b_idx, rows[:, :, None], cols[:, None, :]]  # (B, H, W, C)
    return cropped.permute(0, 3, 1, 2).contiguous()


def _load_gpu_cifar(ds_name: str, data_dir: Path, device: torch.device):
    """Download CIFAR once and return normalized GPU tensors (X_tr, y_tr, X_te, y_te)."""
    if ds_name == "cifar10":
        mean = torch.tensor([0.4914, 0.4822, 0.4465], dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.2470, 0.2435, 0.2616], dtype=torch.float32).view(1, 3, 1, 1)
        ds_cls = torchvision.datasets.CIFAR10
    elif ds_name == "cifar100":
        mean = torch.tensor([0.5071, 0.4867, 0.4408], dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.2675, 0.2565, 0.2761], dtype=torch.float32).view(1, 3, 1, 1)
        ds_cls = torchvision.datasets.CIFAR100
    else:
        raise ValueError(f"Unknown dataset {ds_name}")

    tr = ds_cls(root=str(data_dir), train=True, download=True)
    te = ds_cls(root=str(data_dir), train=False, download=True)

    X_tr = torch.from_numpy(tr.data).permute(0, 3, 1, 2).float() / 255.0
    X_tr = ((X_tr - mean) / std).to(device)
    y_tr = torch.tensor(tr.targets, dtype=torch.long, device=device)

    X_te = torch.from_numpy(te.data).permute(0, 3, 1, 2).float() / 255.0
    X_te = ((X_te - mean) / std).to(device)
    y_te = torch.tensor(te.targets, dtype=torch.long, device=device)
    return X_tr, y_tr, X_te, y_te


class _GPUBuffer:
    """Class-balanced episodic buffer stored cleanly on GPU (strictly training indices)."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.x: torch.Tensor | None = None
        self.y: torch.Tensor | None = None
        self.f: torch.Tensor | None = None

    def __len__(self) -> int:
        return 0 if self.y is None else int(self.y.shape[0])

    def update_balanced(
        self,
        new_x: torch.Tensor,
        new_y: torch.Tensor,
        new_f: torch.Tensor,
        max_total: int,
        rng: np.random.Generator,
    ) -> None:
        if self.x is None:
            all_x, all_y, all_f = new_x, new_y, new_f
        else:
            all_x = torch.cat([self.x, new_x], dim=0)
            all_y = torch.cat([self.y, new_y], dim=0)
            all_f = torch.cat([self.f, new_f], dim=0)

        y_np = all_y.cpu().numpy()
        classes = sorted(set(y_np.tolist()))
        per_cls = max(1, max_total // len(classes))
        keep = []
        for c in classes:
            idx = np.where(y_np == c)[0]
            if len(idx) > per_cls:
                idx = rng.choice(idx, size=per_cls, replace=False)
            keep.extend(idx.tolist())
        keep_t = torch.tensor(keep, dtype=torch.long, device=self.device)
        self.x = all_x[keep_t].detach().clone()
        self.y = all_y[keep_t].detach().clone()
        self.f = all_f[keep_t].detach().clone()


@torch.no_grad()
def extract_features_and_preds(
    model: CIFARResNet18,
    X_sub: torch.Tensor,
    y_sub: torch.Tensor,
    seen_classes: int,
    task1_classes: int,
    batch_size: int = 256,
) -> dict:
    model.eval()
    f2_list, f3_list, f4_list = [], [], []
    pred_cil_list, pred_til_list = [], []
    n = X_sub.shape[0]
    use_amp = X_sub.device.type == "cuda"

    for start in range(0, n, batch_size):
        xb = X_sub[start : start + batch_size]
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
            logits, feats = model.forward_features(xb)
        lf = logits.float()
        pred_cil_list.append(lf[:, :seen_classes].argmax(dim=1).cpu().numpy())
        pred_til_list.append(lf[:, :task1_classes].argmax(dim=1).cpu().numpy())
        f2_list.append(feats["layer2"].float().cpu().numpy())
        f3_list.append(feats["layer3"].float().cpu().numpy())
        f4_list.append(feats["layer4"].float().cpu().numpy())

    y_all = y_sub.cpu().numpy().astype(np.int64)
    p_cil = np.concatenate(pred_cil_list).astype(np.int64)
    p_til = np.concatenate(pred_til_list).astype(np.int64)
    return {
        "layer2": np.concatenate(f2_list, axis=0).astype(np.float32),
        "layer3": np.concatenate(f3_list, axis=0).astype(np.float32),
        "layer4": np.concatenate(f4_list, axis=0).astype(np.float32),
        "labels": y_all,
        "pred_cil": p_cil,
        "pred_til": p_til,
        "acc_cil": float(np.mean(p_cil == y_all)),
        "acc_til": float(np.mean(p_til == y_all)),
    }


def _compute_diagonal_fisher(
    model: CIFARResNet18,
    X_task: torch.Tensor,
    y_task: torch.Tensor,
    seen_classes: int,
    max_samples: int,
    seed: int,
) -> dict[str, torch.Tensor]:
    model.eval()
    rng = np.random.default_rng(seed)
    n = min(int(X_task.shape[0]), max_samples)
    idx = torch.tensor(rng.choice(int(X_task.shape[0]), size=n, replace=False), device=X_task.device)
    fisher = {name: torch.zeros_like(p) for name, p in model.named_parameters() if p.requires_grad}

    total = 0
    for start in range(0, n, 64):
        bi = idx[start : start + 64]
        xb, yb = X_task[bi], y_task[bi]
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(xb)[:, :seen_classes], yb)
        loss.backward()
        bs = int(xb.shape[0])
        for name, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                fisher[name] += (p.grad.detach() ** 2) * bs
        total += bs

    for name in fisher:
        fisher[name] /= max(total, 1)
    return fisher


@torch.no_grad()
def eval_all_seen_cil(
    model: CIFARResNet18,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    seen_classes: int,
) -> float:
    mask = y_te < seen_classes
    X_sub = X_te[mask]
    y_sub = y_te[mask]
    model.eval()
    use_amp = X_sub.device.type == "cuda"
    correct = 0
    for start in range(0, X_sub.shape[0], 256):
        xb = X_sub[start : start + 256]
        yb = y_sub[start : start + 256]
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
            logits = model(xb)
        correct += int((logits[:, :seen_classes].argmax(dim=1) == yb).sum().item())
    return float(correct / max(int(y_sub.shape[0]), 1))


def run_single_experiment(
    ds_cfg: dict,
    regime: str,
    seed: int,
    cfg: dict,
    gpu_cache: dict,
    epochs_override: int | None = None,
) -> dict:
    ds_name = ds_cfg["name"]
    n_classes = int(ds_cfg["n_classes"])
    n_tasks = int(ds_cfg["n_tasks"])
    c_per_task = n_classes // n_tasks
    epochs = int(epochs_override or ds_cfg["epochs_per_task"])
    tcfg = cfg["training"]
    paths = cfg["resolved_paths"]

    run_dir = paths["features_dir"] / f"{ds_name}_{regime}_s{seed}"
    done_marker = run_dir / "run_summary.json"
    if done_marker.exists() and epochs_override is None:
        print(f"[skip] {ds_name} | {regime} | seed={seed} already complete.", flush=True)
        return json.loads(done_marker.read_text(encoding="utf-8"))

    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if ds_name not in gpu_cache:
        gpu_cache[ds_name] = _load_gpu_cifar(ds_name, paths["data_dir"], device)
    X_tr, y_tr, X_te, y_te = gpu_cache[ds_name]

    # Task 1 fixed eval & probe splits (strictly disjoint train vs test!)
    t1_te_mask = y_te < c_per_task
    X_t1_te, y_t1_te = X_te[t1_te_mask], y_te[t1_te_mask]

    t1_tr_idx = torch.where(y_tr < c_per_task)[0].cpu().numpy()
    probe_pick = rng.choice(t1_tr_idx, size=min(2000, len(t1_tr_idx)), replace=False)
    probe_idx_t = torch.tensor(probe_pick, dtype=torch.long, device=device)
    X_t1_probe_tr, y_t1_probe_tr = X_tr[probe_idx_t], y_tr[probe_idx_t]

    model = CIFARResNet18(num_classes=n_classes).to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    ewc_snapshots: list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]] = []
    replay_buf = _GPUBuffer(device=device)

    bs = int(tcfg["batch_size"])
    print(f"\n=== Training {ds_name} | regime={regime} | seed={seed} | device={device} ===", flush=True)
    task_records = []

    for task_idx in range(n_tasks):
        lo = task_idx * c_per_task
        hi = (task_idx + 1) * c_per_task
        seen_classes = hi

        if regime == "joint":
            set_seed(seed + task_idx)
            model = CIFARResNet18(num_classes=n_classes).to(device)
            task_mask = y_tr < seen_classes
        else:
            task_mask = (y_tr >= lo) & (y_tr < hi)

        X_cur = X_tr[task_mask]
        y_cur = y_tr[task_mask]
        n_cur = int(X_cur.shape[0])

        opt = torch.optim.SGD(
            model.parameters(),
            lr=float(tcfg["lr"]),
            momentum=float(tcfg["momentum"]),
            weight_decay=float(tcfg["weight_decay"]),
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        for ep in range(epochs):
            model.train()
            perm = torch.randperm(n_cur, device=device)
            for step_i, start in enumerate(range(0, n_cur, bs)):
                bi = perm[start : start + bs]
                xb = gpu_augment_cifar(X_cur[bi])
                yb = y_cur[bi]

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                    logits, _ = model.forward_features(xb)
                    loss = F.cross_entropy(logits[:, :seen_classes], yb)

                    if regime == "ewc" and ewc_snapshots:
                        ewc_pen = torch.tensor(0.0, device=device)
                        for f_dict, p_star in ewc_snapshots:
                            for pname, p in model.named_parameters():
                                if pname in f_dict:
                                    ewc_pen = ewc_pen + torch.sum(f_dict[pname] * (p - p_star[pname]) ** 2)
                        loss = loss + 0.5 * float(tcfg["ewc_lambda"]) * ewc_pen

                    if regime in {"replay", "replay_distill"} and len(replay_buf) > 0:
                        b_n = min(bs, len(replay_buf))
                        b_idx = torch.randint(0, len(replay_buf), (b_n,), device=device)
                        bx = gpu_augment_cifar(replay_buf.x[b_idx])
                        by = replay_buf.y[b_idx]
                        b_logits, b_feats = model.forward_features(bx)
                        loss = loss + F.cross_entropy(b_logits[:, :seen_classes], by)
                        if regime == "replay_distill":
                            bf = replay_buf.f[b_idx]
                            loss = loss + float(tcfg["distill_alpha"]) * F.mse_loss(b_feats["layer4"], bf)

                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()

                # Gentle GPU duty-cycle pacing to keep sustained laptop wattage & temp low
                if (step_i + 1) % BATCH_PACE_EVERY == 0:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    time.sleep(BATCH_PACE_SLEEP_S)

            sched.step()
            thermal_guard(f"{ds_name}/{regime}/T{task_idx+1}/ep{ep+1}")

        # Post-task consolidation updates (strictly training data)
        if regime == "ewc":
            fisher = _compute_diagonal_fisher(
                model, X_cur, y_cur, seen_classes,
                max_samples=int(tcfg["ewc_fisher_samples"]), seed=seed + task_idx,
            )
            p_star = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
            ewc_snapshots.append((fisher, p_star))

        if regime in {"replay", "replay_distill"}:
            cand_n = min(n_cur, int(ds_cfg["buffer_size"]))
            cand_idx = torch.tensor(rng.choice(n_cur, size=cand_n, replace=False), device=device)
            cx = X_cur[cand_idx]
            cy = y_cur[cand_idx]
            model.eval()
            cfeats = []
            with torch.no_grad():
                for st in range(0, cand_n, 256):
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                        _, cf = model.forward_features(cx[st : st + 256])
                    cfeats.append(cf["layer4"].float())
            replay_buf.update_balanced(cx, cy, torch.cat(cfeats, dim=0), int(ds_cfg["buffer_size"]), rng)

        # Evaluate and cache Task-1 representations
        t1_test_out = extract_features_and_preds(model, X_t1_te, y_t1_te, seen_classes, c_per_task)
        t1_train_out = extract_features_and_preds(model, X_t1_probe_tr, y_t1_probe_tr, seen_classes, c_per_task)
        all_cil = eval_all_seen_cil(model, X_te, y_te, seen_classes)

        np.savez_compressed(
            run_dir / f"task1_feats_t{task_idx + 1}.npz",
            test_layer2=t1_test_out["layer2"].astype(np.float16),
            test_layer3=t1_test_out["layer3"].astype(np.float16),
            test_layer4=t1_test_out["layer4"].astype(np.float32),
            test_labels=t1_test_out["labels"],
            test_pred_cil=t1_test_out["pred_cil"],
            test_pred_til=t1_test_out["pred_til"],
            train_layer4=t1_train_out["layer4"].astype(np.float16),
            train_labels=t1_train_out["labels"],
            fc_weight=model.net.fc.weight.detach().cpu().numpy()[:seen_classes].astype(np.float32),
            fc_bias=model.net.fc.bias.detach().cpu().numpy()[:seen_classes].astype(np.float32),
        )

        rec = {
            "task": task_idx + 1,
            "seen_classes": seen_classes,
            "task1_class_il": t1_test_out["acc_cil"],
            "task1_task_il": t1_test_out["acc_til"],
            "all_seen_class_il": all_cil,
        }
        task_records.append(rec)
        print(
            f"  [T{task_idx+1}/{n_tasks}] Task1 Class-IL={rec['task1_class_il']:.3f} | "
            f"Task1 Task-IL={rec['task1_task_il']:.3f} | All-Seen Class-IL={rec['all_seen_class_il']:.3f}",
            flush=True,
        )
        if epochs_override is None:
            time.sleep(BETWEEN_TASK_COOLDOWN_S)
            thermal_guard(f"{ds_name}/{regime}/post-T{task_idx+1}")

    summary = {
        "dataset": ds_name,
        "regime": regime,
        "seed": seed,
        "epochs_per_task": epochs,
        "task_records": task_records,
    }
    if epochs_override is None:
        done_marker.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    del model
    gc.collect()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train continual learning regimes and cache representations.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "experiment.yaml"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    # Cap CPU threads so shared laptop CPU/GPU heatpipes stay cool
    torch.set_num_threads(4)
    cfg = load_config(args.config)
    gpu_cache: dict = {}

    if args.smoke:
        print("=== Running GPU smoke gate (1 epoch, CIFAR-10, SGD + EWC + Replay+Anchor) ===", flush=True)
        ds_cfg = cfg["datasets"][0]
        for reg in ("sgd", "ewc", "replay_distill"):
            run_single_experiment(ds_cfg, reg, seed=42, cfg=cfg, gpu_cache=gpu_cache, epochs_override=1)
        print("SMOKE GATE PASSED.", flush=True)
        return

    for ds_cfg in cfg["datasets"]:
        for regime in cfg["regimes"]:
            for seed in cfg["seeds"]:
                run_single_experiment(ds_cfg, regime, int(seed), cfg, gpu_cache=gpu_cache)


if __name__ == "__main__":
    main()
