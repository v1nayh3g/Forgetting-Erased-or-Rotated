#!/usr/bin/env python3
"""Compute retrained linear probes, 3-metric invariance hierarchy, manifold geometry,
and export precomputed JSON + real test thumbnails for the 30-second interactive demo.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torchvision
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import (
    align_2d_procrustes,
    manifold_separability_ratio,
    orthogonal_procrustes_similarity,
    principal_subspace_angle_deg,
    soft_matching_score,
    unbiased_linear_cka,
)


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


def fit_retrained_linear_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    C: float = 1.0,
    max_iter: int = 300,
) -> float:
    """Fit a fresh L2 linear probe on frozen Task-1 training features; evaluate strictly on test."""
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train.astype(np.float64))
    Xte = scaler.transform(X_test.astype(np.float64))
    clf = LogisticRegression(C=C, max_iter=max_iter, solver="lbfgs")
    clf.fit(Xtr, y_train)
    return float(np.mean(clf.predict(Xte) == y_test))


def _export_demo_cifar10_visuals(cfg: dict, fdir: Path) -> dict:
    """Build 2D Procrustes-aligned Task-1 cluster trajectory and 6 concrete test-image strips."""
    paths = cfg["resolved_paths"]
    test_ds = torchvision.datasets.CIFAR10(root=str(paths["data_dir"]), train=False, download=False)
    class_names = list(test_ds.classes)  # ['airplane', 'automobile', 'bird', 'cat', ...]

    t1_idx = [i for i, y in enumerate(test_ds.targets) if int(y) in (0, 1)]
    rng = np.random.default_rng(42)
    # 300 balanced points (150 airplanes, 150 automobiles) for crisp 60-FPS web animation
    idx_0 = [k for k, orig in enumerate(t1_idx) if int(test_ds.targets[orig]) == 0][:150]
    idx_1 = [k for k, orig in enumerate(t1_idx) if int(test_ds.targets[orig]) == 1][:150]
    vis_sub = idx_0 + idx_1
    vis_labels = [0] * len(idx_0) + [1] * len(idx_1)

    trajectories = {}
    sample_preds = {reg: [] for reg in ["sgd", "ewc", "replay", "replay_distill", "joint"]}
    sample_local_indices = [idx_0[2], idx_0[9], idx_0[17], idx_1[3], idx_1[11], idx_1[20]]

    for regime in ["sgd", "ewc", "replay", "replay_distill", "joint"]:
        run_dir = fdir / f"cifar10_{regime}_s42"
        if not run_dir.exists():
            continue

        # Reference 2D PCA basis at Task 1
        d1 = np.load(run_dir / "task1_feats_t1.npz")
        X1 = d1["test_layer4"].astype(np.float64)[vis_sub]
        mu1 = X1.mean(axis=0, keepdims=True)
        _, _, vt1 = np.linalg.svd(X1 - mu1, full_matrices=False)
        basis_2d = vt1[:2].T  # (512, 2)
        ref_2d = (X1 - mu1) @ basis_2d
        # Normalize to roughly [-1, 1]
        scale = float(np.percentile(np.abs(ref_2d), 98)) or 1.0
        ref_2d = ref_2d / scale

        # Frozen Task-1 decision normal vector projected into 2D
        w1 = d1["fc_weight"]  # (2, 512)
        b1 = d1["fc_bias"]
        w_diff = (w1[1] - w1[0])  # hyperplane normal separating class 1 vs class 0
        w_2d = w_diff @ basis_2d
        wn = float(np.linalg.norm(w_2d)) or 1.0
        w_2d = (w_2d / wn).tolist()

        frames = []
        preds_per_task = []
        for t in range(1, 6):
            dt = np.load(run_dir / f"task1_feats_t{t}.npz")
            Xt = dt["test_layer4"].astype(np.float64)[vis_sub]
            mut = Xt.mean(axis=0, keepdims=True)
            _, _, vtt = np.linalg.svd(Xt - mut, full_matrices=False)
            cur_2d = ((Xt - mut) @ vtt[:2].T)
            cur_scale = float(np.percentile(np.abs(cur_2d), 98)) or 1.0
            cur_2d = cur_2d / cur_scale
            aligned_2d = align_2d_procrustes(ref_2d, cur_2d)

            pred_cil_vis = dt["test_pred_cil"][vis_sub]
            correct_mask = (pred_cil_vis == np.asarray(vis_labels)).astype(int).tolist()
            frames.append({
                "task": t,
                "xy": np.round(aligned_2d, 3).tolist(),
                "correct": correct_mask,
            })
            preds_per_task.append([class_names[int(dt["test_pred_cil"][li])] for li in sample_local_indices])

        trajectories[regime] = {
            "labels": vis_labels,
            "frozen_normal_2d": [round(v, 4) for v in w_2d],
            "frames": frames,
        }
        sample_preds[regime] = preds_per_task

    # Export 6 crisp upscaled CIFAR-10 thumbnails for the bottom prediction strip
    img_dir = ROOT / "demo" / "assets" / "imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    sample_cards = []
    for s_i, local_i in enumerate(sample_local_indices):
        orig_i = t1_idx[local_i]
        arr = test_ds.data[orig_i]
        true_name = class_names[int(test_ds.targets[orig_i])]
        fname = f"sample_{s_i}_{true_name}.png"
        Image.fromarray(arr).resize((128, 128), Image.Resampling.NEAREST).save(img_dir / fname)
        sample_cards.append({
            "true_label": true_name,
            "src": f"assets/imgs/{fname}",
            "preds": {
                reg: [sample_preds[reg][t_i][s_i] for t_i in range(5)]
                for reg in sample_preds
                if sample_preds[reg]
            },
        })

    return {
        "class_names": class_names,
        "task_labels": [
            "T1: airplane, automobile",
            "T2: + bird, cat",
            "T3: + deer, dog",
            "T4: + frog, horse",
            "T5: + ship, truck",
        ],
        "trajectories": trajectories,
        "sample_cards": sample_cards,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze continual-learning geometry and retrained probes.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "experiment.yaml"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = cfg["resolved_paths"]
    fdir = paths["features_dir"]
    acfg = cfg["analysis"]
    layers = list(acfg["layers"])
    subspace_k = int(acfg["subspace_k"])

    all_results = {"datasets": {}}

    for ds_cfg in cfg["datasets"]:
        ds_name = ds_cfg["name"]
        n_tasks = int(ds_cfg["n_tasks"])
        ds_out = {"n_tasks": n_tasks, "regimes": {}}
        print(f"\n================ Analyzing {ds_name.upper()} ================")

        for regime in cfg["regimes"]:
            seed_runs = []
            for seed in cfg["seeds"]:
                run_dir = fdir / f"{ds_name}_{regime}_s{int(seed)}"
                sum_path = run_dir / "run_summary.json"
                if not sum_path.exists():
                    raise FileNotFoundError(f"Missing completed run: {sum_path}")
                run_sum = json.loads(sum_path.read_text(encoding="utf-8"))

                # Load Task 1 reference features at t=1
                ref_npz = np.load(run_dir / "task1_feats_t1.npz")
                ref_feats = {ly: ref_npz[f"test_{ly}"].astype(np.float64) for ly in layers}

                per_task = []
                for t in range(1, n_tasks + 1):
                    cur_npz = np.load(run_dir / f"task1_feats_t{t}.npz")
                    y_test = cur_npz["test_labels"]
                    y_train = cur_npz["train_labels"]

                    # Retrained linear probe on frozen layer4 features
                    probe_acc = fit_retrained_linear_probe(
                        cur_npz["train_layer4"],
                        y_train,
                        cur_npz["test_layer4"],
                        y_test,
                        C=float(acfg["probe_C"]),
                        max_iter=int(acfg["probe_max_iter"]),
                    )
                    rec = run_sum["task_records"][t - 1]
                    cil_acc = float(rec["task1_class_il"])
                    til_acc = float(rec["task1_task_il"])

                    layer_metrics = {}
                    for ly in layers:
                        X_ref = ref_feats[ly]
                        X_cur = cur_npz[f"test_{ly}"].astype(np.float64)
                        # Subsample to 1,000 test points if needed for fast unbiased CKA (N x N Gram)
                        n_cka = min(1000, X_ref.shape[0])
                        cka_val = unbiased_linear_cka(X_ref[:n_cka], X_cur[:n_cka])
                        proc_val = orthogonal_procrustes_similarity(X_ref, X_cur)
                        sm_val = soft_matching_score(X_ref, X_cur)
                        ang_deg = principal_subspace_angle_deg(X_ref, X_cur, k=subspace_k)
                        man = manifold_separability_ratio(X_cur, y_test)
                        layer_metrics[ly] = {
                            "cka": cka_val,
                            "procrustes": proc_val,
                            "soft_matching": sm_val,
                            "subspace_angle_deg": ang_deg,
                            "separability": man["separability"],
                            "radius": man["radius"],
                        }

                    per_task.append({
                        "task": t,
                        "task1_class_il": cil_acc,
                        "task1_task_il": til_acc,
                        "all_seen_class_il": float(rec["all_seen_class_il"]),
                        "task1_retrained_probe": probe_acc,
                        "hidden_memory_gap": probe_acc - cil_acc,
                        "layers": layer_metrics,
                    })
                seed_runs.append(per_task)

            # Aggregate across seeds (mean & std/sem)
            n_s = len(seed_runs)
            agg = {
                "n_seeds": n_s,
                "tasks": list(range(1, n_tasks + 1)),
            }
            for scalar_key in [
                "task1_class_il",
                "task1_task_il",
                "all_seen_class_il",
                "task1_retrained_probe",
                "hidden_memory_gap",
            ]:
                arr = np.array([[sr[t][scalar_key] for t in range(n_tasks)] for sr in seed_runs], dtype=np.float64)
                agg[f"{scalar_key}_mean"] = arr.mean(axis=0).tolist()
                agg[f"{scalar_key}_std"] = arr.std(axis=0, ddof=1).tolist() if n_s > 1 else [0.0] * n_tasks

            agg["layers"] = {}
            for ly in layers:
                ly_agg = {}
                for mkey in ["cka", "procrustes", "soft_matching", "subspace_angle_deg", "separability", "radius"]:
                    arr = np.array(
                        [[sr[t]["layers"][ly][mkey] for t in range(n_tasks)] for sr in seed_runs],
                        dtype=np.float64,
                    )
                    ly_agg[f"{mkey}_mean"] = arr.mean(axis=0).tolist()
                    ly_agg[f"{mkey}_std"] = arr.std(axis=0, ddof=1).tolist() if n_s > 1 else [0.0] * n_tasks
                agg["layers"][ly] = ly_agg

            ds_out["regimes"][regime] = agg
            l4 = agg["layers"]["layer4"]
            print(
                f"  [{regime:<14}] T5 Class-IL={agg['task1_class_il_mean'][-1]:.3f} | "
                f"Probe={agg['task1_retrained_probe_mean'][-1]:.3f} (Gap={agg['hidden_memory_gap_mean'][-1]:+.3f}) | "
                f"L4 CKA={l4['cka_mean'][-1]:.3f}, Proc={l4['procrustes_mean'][-1]:.3f}, "
                f"SoftMatch={l4['soft_matching_mean'][-1]:.3f}, Angle={l4['subspace_angle_deg_mean'][-1]:.1f} deg"
            )

        all_results["datasets"][ds_name] = ds_out

    all_results["demo_cifar10"] = _export_demo_cifar10_visuals(cfg, fdir)

    out_metrics = paths["metrics_dir"] / "continual_geometry_results.json"
    out_demo = paths["demo_data_dir"] / "results.json"
    txt = json.dumps(all_results)
    out_metrics.write_text(txt, encoding="utf-8")
    out_demo.write_text(txt, encoding="utf-8")
    print(f"\nSaved complete continual-learning geometry results -> {out_metrics} and {out_demo}")


if __name__ == "__main__":
    main()
