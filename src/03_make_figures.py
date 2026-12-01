#!/usr/bin/env python3
"""Generate 3 publication-grade editorial figures (PNG + SVG) for Project 2.

Shared colorblind-audited editorial palette:
- Warm paper canvas: #FAF9F6
- Primary ink:       #141413
- Plain SGD:         #6B7280 (dashed muted stone)
- EWC:               #2B5C8F (slate-blue)
- Replay:            #D94E34 (vermilion)
- Replay + Distill:  #8F2D56 (deep plum)
- Joint Upper Bound: #0D9488 (teal dash-dot)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]

PALETTE = {
    "bg": "#FAF9F6",
    "ink": "#141413",
    "muted": "#5C5B57",
    "spine": "#D8D5CE",
    "sgd": "#6B7280",
    "ewc": "#2B5C8F",
    "replay": "#D94E34",
    "replay_distill": "#8F2D56",
    "joint": "#0D9488",
}

REGIME_STYLE = {
    "sgd": ("Plain SGD", PALETTE["sgd"], "--", "o"),
    "ewc": ("EWC (Fisher)", PALETTE["ewc"], "-", "s"),
    "replay": ("Experience Replay", PALETTE["replay"], "-", "^"),
    "replay_distill": ("Replay + Feature Anchor", PALETTE["replay_distill"], "-", "D"),
    "joint": ("Joint Offline (Upper Bound)", PALETTE["joint"], "-.", "v"),
}


def _apply_rc() -> None:
    plt.rcParams.update({
        "figure.facecolor": PALETTE["bg"],
        "axes.facecolor": PALETTE["bg"],
        "axes.edgecolor": PALETTE["spine"],
        "axes.linewidth": 0.9,
        "axes.labelcolor": PALETTE["ink"],
        "axes.titlecolor": PALETTE["ink"],
        "xtick.color": PALETTE["muted"],
        "ytick.color": PALETTE["muted"],
        "text.color": PALETTE["ink"],
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "IBM Plex Sans", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.facecolor": PALETTE["bg"],
        "savefig.dpi": 300,
    })


def _plot_band(ax, x, mean, std, color, ls, marker, lw=2.1, clip_01: bool = True):
    m = np.asarray(mean, dtype=np.float64)
    s = np.asarray(std, dtype=np.float64)
    lo, hi = m - s, m + s
    if clip_01:
        lo = np.clip(lo, -0.05, 1.05)
        hi = np.clip(hi, -0.05, 1.05)
    ax.fill_between(x, lo, hi, color=color, alpha=0.14)
    ax.plot(x, m, color=color, ls=ls, lw=lw, marker=marker, markersize=5.0)


def make_fig1_erased_vs_rotated(data: dict, out_dir: Path) -> None:
    """Figure 1: Behavioral Class-IL Forgetting vs. Hidden Surviving Memory (Retrained Probe)."""
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), sharex=True, sharey=True)
    fig.subplots_adjust(hspace=0.22, wspace=0.14, top=0.80, bottom=0.09, left=0.09, right=0.96)

    ds_rows = [("cifar10", "Split CIFAR-10\n(2 classes/task)"), ("cifar100", "Split CIFAR-100\n(20 classes/task)")]
    col_specs = [
        ("task1_class_il", "What the Network Acts Like It Knows (Task 1 Class-IL)"),
        ("task1_retrained_probe", "What Still Lives in Hidden Layer 4 (Retrained Probe)"),
    ]

    for r_i, (ds_key, ds_label) in enumerate(ds_rows):
        ds = data["datasets"][ds_key]
        tasks = np.asarray(ds["regimes"]["sgd"]["tasks"])
        for c_i, (metric_key, col_title) in enumerate(col_specs):
            ax = axes[r_i, c_i]
            for reg in ["joint", "replay_distill", "replay", "ewc", "sgd"]:
                _, col, ls, mk = REGIME_STYLE[reg]
                rd = ds["regimes"][reg]
                _plot_band(ax, tasks, rd[f"{metric_key}_mean"], rd[f"{metric_key}_std"], col, ls, mk)

            if r_i == 0:
                ax.set_title(col_title, fontsize=10.5, fontweight="bold", loc="left", pad=10)
            if c_i == 0:
                ax.set_ylabel(f"{ds_label}\nTask 1 Accuracy", fontsize=9.5, fontweight="semibold")
            if r_i == 1:
                ax.set_xlabel("Current task boundary", fontsize=9.5)
            ax.set_xticks(tasks)
            ax.set_xticklabels([f"T{t}" for t in tasks])
            ax.set_ylim(-0.04, 1.05)
            ax.grid(axis="y", color=PALETTE["spine"], alpha=0.5, lw=0.6)

            # Annotate SGD hidden memory gap at T5 cleanly
            if c_i == 1:
                sgd_gap = ds["regimes"]["sgd"]["hidden_memory_gap_mean"][-1]
                ewc_gap = ds["regimes"]["ewc"]["hidden_memory_gap_mean"][-1]
                ax.text(
                    0.98, 0.06,
                    f"Hidden memory gap at T5: SGD {sgd_gap:+.2f} | EWC {ewc_gap:+.2f}",
                    transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=8.2, color=PALETTE["ink"], fontweight="semibold",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor=PALETTE["bg"], edgecolor=PALETTE["spine"], alpha=0.9),
                )

    handles = [
        Line2D([0], [0], color=col, lw=2.2, ls=ls, marker=mk, markersize=5, label=lbl)
        for lbl, col, ls, mk in REGIME_STYLE.values()
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.085, 0.905), ncol=3, frameon=False, fontsize=8.8)
    fig.suptitle(
        "Catastrophic Forgetting Is Mostly Readout Misalignment, Not Erasure (n = 3 seeds)",
        fontsize=12.5, fontweight="bold", x=0.09, ha="left", y=0.96,
    )
    fig.text(
        0.09, 0.922,
        "Even when Plain SGD and EWC drop to 0% Class-IL accuracy on Task 1, a fresh linear probe recovers high accuracy from frozen Layer 4.",
        fontsize=9.0, color=PALETTE["muted"],
    )

    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"fig1_erased_vs_rotated.{ext}")
    plt.close(fig)


def make_fig2_invariance_hierarchy(data: dict, out_dir: Path) -> None:
    """Figure 2: Invariance Hierarchy (Unbiased CKA vs Orthogonal Procrustes vs Soft Matching)."""
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 7.4), sharex=True, sharey=True)
    fig.subplots_adjust(hspace=0.22, wspace=0.14, top=0.77, bottom=0.09, left=0.08, right=0.97)

    ds_rows = [("cifar10", "Split CIFAR-10\n(Layer 4)"), ("cifar100", "Split CIFAR-100\n(Layer 4)")]
    metrics = [
        ("cka", "Unbiased Linear CKA\n(Rotation-invariant)"),
        ("procrustes", "Orthogonal Procrustes\n(Kendall shape metric)"),
        ("soft_matching", "Soft Matching (s_T)\n(Rotation-sensitive single units)"),
    ]

    for r_i, (ds_key, ds_label) in enumerate(ds_rows):
        ds = data["datasets"][ds_key]
        tasks = np.asarray(ds["regimes"]["sgd"]["tasks"])
        for c_i, (mkey, mtitle) in enumerate(metrics):
            ax = axes[r_i, c_i]
            for reg in ["joint", "replay_distill", "replay", "ewc", "sgd"]:
                _, col, ls, mk = REGIME_STYLE[reg]
                l4 = ds["regimes"][reg]["layers"]["layer4"]
                _plot_band(ax, tasks, l4[f"{mkey}_mean"], l4[f"{mkey}_std"], col, ls, mk)

            if r_i == 0:
                ax.set_title(mtitle, fontsize=10.2, fontweight="bold", loc="left", pad=8)
            if c_i == 0:
                ax.set_ylabel(f"{ds_label}\nSimilarity to T1", fontsize=9.2, fontweight="semibold")
            if r_i == 1:
                ax.set_xlabel("Task boundary", fontsize=9.2)
            ax.set_xticks(tasks)
            ax.set_xticklabels([f"T{t}" for t in tasks])
            ax.set_ylim(0.0, 1.06)
            ax.grid(axis="y", color=PALETTE["spine"], alpha=0.5, lw=0.6)

    handles = [
        Line2D([0], [0], color=col, lw=2.2, ls=ls, marker=mk, markersize=5, label=lbl)
        for lbl, col, ls, mk in REGIME_STYLE.values()
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.075, 0.895), ncol=5, frameon=False, fontsize=8.5, columnspacing=1.1)
    fig.suptitle(
        "The Metric Invariance Hierarchy Exposes Single-Neuron Drift Inside Stable Population Geometry",
        fontsize=12.5, fontweight="bold", x=0.08, ha="left", y=0.96,
    )
    fig.text(
        0.08, 0.92,
        "Comparing Task-1 representations at T1 vs. T2-T5: rotation-invariant metrics stay high even as Soft Matching reveals basis rotation.",
        fontsize=9.0, color=PALETTE["muted"],
    )

    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"fig2_invariance_hierarchy.{ext}")
    plt.close(fig)


def make_fig3_subspace_and_manifolds(data: dict, out_dir: Path) -> None:
    """Figure 3: Layer-wise Drift (Layer 2 vs 3 vs 4 at T5) + Subspace Rotation & Manifold Separability."""
    ds = data["datasets"]["cifar100"]
    tasks = np.asarray(ds["regimes"]["sgd"]["tasks"])
    regimes = ["sgd", "ewc", "replay", "replay_distill", "joint"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.6, 4.4))
    fig.subplots_adjust(wspace=0.28, top=0.77, bottom=0.16, left=0.06, right=0.97)

    # Panel A: Soft Matching at T5 across depth (layer2 -> layer3 -> layer4)
    layers = ["layer2", "layer3", "layer4"]
    x_l = np.arange(len(layers))
    for reg in regimes:
        _, col, ls, mk = REGIME_STYLE[reg]
        vals = [ds["regimes"][reg]["layers"][ly]["soft_matching_mean"][-1] for ly in layers]
        errs = [ds["regimes"][reg]["layers"][ly]["soft_matching_std"][-1] for ly in layers]
        ax1.errorbar(x_l, vals, yerr=errs, color=col, ls=ls, lw=2.0, marker=mk, markersize=5, capsize=3)
    ax1.set_xticks(x_l)
    ax1.set_xticklabels(["Early\n(Layer 2)", "Mid\n(Layer 3)", "Penultimate\n(Layer 4)"])
    ax1.set_ylabel("Soft Matching (T1 vs T5)")
    ax1.set_title("Depth Profile of Unit Drift", fontsize=10.2, fontweight="bold", loc="left", pad=8)
    ax1.set_ylim(0.0, 1.05)
    ax1.grid(axis="y", color=PALETTE["spine"], alpha=0.5, lw=0.6)

    # Panel B: Top-10 Principal Subspace Rotation Angle across Tasks 1..5 (Layer 4)
    for reg in regimes:
        _, col, ls, mk = REGIME_STYLE[reg]
        l4 = ds["regimes"][reg]["layers"]["layer4"]
        _plot_band(ax2, tasks, l4["subspace_angle_deg_mean"], l4["subspace_angle_deg_std"], col, ls, mk, clip_01=False)
    ax2.set_xticks(tasks)
    ax2.set_xticklabels([f"T{t}" for t in tasks])
    ax2.set_xlabel("Task boundary")
    ax2.set_ylabel("Mean principal angle (deg)")
    ax2.set_title("Subspace Rotation (Top-10 PCs)", fontsize=10.2, fontweight="bold", loc="left", pad=8)
    ax2.grid(axis="y", color=PALETTE["spine"], alpha=0.5, lw=0.6)

    # Panel C: Task-1 Class-Manifold Separability Ratio across Tasks 1..5 (Layer 4)
    for reg in regimes:
        _, col, ls, mk = REGIME_STYLE[reg]
        l4 = ds["regimes"][reg]["layers"]["layer4"]
        _plot_band(ax3, tasks, l4["separability_mean"], l4["separability_std"], col, ls, mk, clip_01=False)
    ax3.set_xticks(tasks)
    ax3.set_xticklabels([f"T{t}" for t in tasks])
    ax3.set_xlabel("Task boundary")
    ax3.set_ylabel("Centroid distance / radius ratio")
    ax3.set_title("Task-1 Manifold Separability", fontsize=10.2, fontweight="bold", loc="left", pad=8)
    ax3.grid(axis="y", color=PALETTE["spine"], alpha=0.5, lw=0.6)

    handles = [
        Line2D([0], [0], color=col, lw=2.2, ls=ls, marker=mk, markersize=5, label=lbl)
        for lbl, col, ls, mk in REGIME_STYLE.values()
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.055, 0.89), ncol=5, frameon=False, fontsize=8.3, columnspacing=1.1)
    fig.suptitle(
        "Where Geometry Breaks Across Depth and Subspace Rotation (Split CIFAR-100, 20 Task-1 Classes)",
        fontsize=12.0, fontweight="bold", x=0.06, ha="left", y=0.96,
    )

    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"fig3_subspace_and_manifolds.{ext}")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 3 editorial figures for Project 2.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "experiment.yaml"))
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    res_path = (ROOT / cfg["paths"]["metrics_dir"] / "continual_geometry_results.json").resolve()
    out_dir = (ROOT / cfg["paths"]["figures_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    data = json.loads(res_path.read_text(encoding="utf-8"))
    _apply_rc()
    make_fig1_erased_vs_rotated(data, out_dir)
    make_fig2_invariance_hierarchy(data, out_dir)
    make_fig3_subspace_and_manifolds(data, out_dir)
    print(f"Generated 3 editorial figures (PNG + SVG) in {out_dir}")


if __name__ == "__main__":
    main()
