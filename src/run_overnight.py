#!/usr/bin/env python3
"""Resumable overnight runner for Project 2 with pre-flight smoke gate and post-run verifier."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _run(label: str, cmd: list[str], log_file: Path) -> None:
    t0 = time.time()
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    banner = f"\n[{stamp}] >>> START: {label}\n    CMD: {' '.join(cmd)}\n"
    print(banner, flush=True)
    with log_file.open("a", encoding="utf-8") as lf:
        lf.write(banner)

    proc = subprocess.run(cmd, cwd=str(ROOT))
    mins = (time.time() - t0) / 60.0
    if proc.returncode != 0:
        msg = f"[FAIL] {label} exited with code {proc.returncode} after {mins:.1f} min\n"
        print(msg, flush=True)
        with log_file.open("a", encoding="utf-8") as lf:
            lf.write(msg)
        raise SystemExit(proc.returncode)

    done = f"[DONE] {label} finished in {mins:.1f} min\n"
    print(done, flush=True)
    with log_file.open("a", encoding="utf-8") as lf:
        lf.write(done)


def _verify_outputs() -> None:
    res_path = ROOT / "results" / "metrics" / "continual_geometry_results.json"
    demo_path = ROOT / "demo" / "data" / "results.json"
    assert res_path.exists() and demo_path.exists(), "Missing results JSON!"
    data = json.loads(res_path.read_text(encoding="utf-8"))

    for ds in ("cifar10", "cifar100"):
        assert ds in data["datasets"], f"Missing dataset {ds}"
        for reg in ("sgd", "ewc", "replay", "replay_distill", "joint"):
            rd = data["datasets"][ds]["regimes"][reg]
            assert rd["n_seeds"] == 3, f"Expected 3 seeds for {ds}/{reg}"
            vals = np.asarray(rd["task1_class_il_mean"] + rd["task1_retrained_probe_mean"])
            assert np.all(np.isfinite(vals)), f"NaN/Inf detected in {ds}/{reg}"

    for fig in ("fig1_erased_vs_rotated", "fig2_invariance_hierarchy", "fig3_subspace_and_manifolds"):
        for ext in ("png", "svg"):
            p = ROOT / "results" / "figures" / f"{fig}.{ext}"
            assert p.exists() and p.stat().st_size > 10_000, f"Missing/corrupt figure: {p}"

    print("[VERIFIED] All 30 runs (2 datasets x 5 regimes x 3 seeds), zero NaNs, 6 figure files, and demo JSON valid.")


def main() -> None:
    log_file = ROOT / "results" / "overnight_run.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    t_start = time.time()

    _run("Pre-flight invariance hierarchy & leakage tests", [py, "tests/test_metrics_cl.py"], log_file)
    # Skip smoke gate if resuming a partially completed overnight run
    existing_runs = list((ROOT / "results" / "features").glob("*/run_summary.json"))
    if not existing_runs:
        _run("60-second GPU smoke gate", [py, "-u", "src/01_train_cl.py", "--smoke"], log_file)
    _run("Full continual-learning training (2 datasets x 5 regimes x 3 seeds)", [py, "-u", "src/01_train_cl.py"], log_file)
    _run("Retrained probes, invariance hierarchy, manifold geometry & demo export", [py, "-u", "src/02_geometry_and_probes.py"], log_file)
    _run("Generate 3 editorial figures (PNG + SVG)", [py, "-u", "src/03_make_figures.py"], log_file)
    _verify_outputs()

    total = (time.time() - t_start) / 60.0
    print(f"\nALL PROJECT 2 STAGES COMPLETE in {total:.1f} min ({total / 60:.2f} hrs).")


if __name__ == "__main__":
    main()
