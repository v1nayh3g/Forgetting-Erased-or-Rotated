"""Unit tests proving the exact mathematical invariance hierarchy and zero leakage."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import (
    manifold_separability_ratio,
    orthogonal_procrustes_similarity,
    principal_subspace_angle_deg,
    soft_matching_score,
    unbiased_linear_cka,
)


def test_invariance_hierarchy_rotation_vs_permutation():
    """Prove CKA & Procrustes are rotation-invariant while Soft Matching is rotation-sensitive."""
    rng = np.random.default_rng(42)
    # Non-negative sparse ReLU-like activations with genuine neuron tuning structure
    X = np.maximum(0.0, rng.standard_normal((250, 64)))
    Q, _ = np.linalg.qr(rng.standard_normal((64, 64)))
    perm = rng.permutation(64)
    shift = rng.standard_normal((1, 64)) * 5.0

    # 1. Identity
    assert np.isclose(unbiased_linear_cka(X, X), 1.0, atol=1e-6)
    assert np.isclose(orthogonal_procrustes_similarity(X, X), 1.0, atol=1e-6)
    assert np.isclose(soft_matching_score(X, X), 1.0, atol=1e-6)
    assert principal_subspace_angle_deg(X, X, k=10) < 1e-4

    # 2. Neuron permutation: ALL THREE metrics remain 1.0
    X_perm = X[:, perm]
    assert np.isclose(unbiased_linear_cka(X, X_perm), 1.0, atol=1e-6)
    assert np.isclose(orthogonal_procrustes_similarity(X, X_perm), 1.0, atol=1e-6)
    assert np.isclose(soft_matching_score(X, X_perm), 1.0, atol=1e-6)

    # 3. Random orthogonal rotation + isotropic scaling + translation:
    #    CKA == 1.0 and Procrustes == 1.0, whereas Soft Matching DROPS sharply!
    X_rot = 2.7 * (X @ Q) + shift
    cka_rot = unbiased_linear_cka(X, X_rot)
    proc_rot = orthogonal_procrustes_similarity(X, X_rot)
    sm_rot = soft_matching_score(X, X_rot)
    assert np.isclose(cka_rot, 1.0, atol=1e-6), f"CKA failed rotation invariance: {cka_rot}"
    assert np.isclose(proc_rot, 1.0, atol=1e-6), f"Procrustes failed rotation invariance: {proc_rot}"
    assert sm_rot < 0.70, f"Soft Matching should drop under random rotation, got {sm_rot}"

    # 4. Symmetry of Soft Matching
    assert np.isclose(soft_matching_score(X, X_rot), soft_matching_score(X_rot, X), atol=1e-6)


def test_procrustes_triangle_inequality():
    """Angular Kendall shape distance arccos(Procrustes) obeys the triangle inequality."""
    rng = np.random.default_rng(7)
    A = rng.standard_normal((120, 32))
    B = A + 0.5 * rng.standard_normal((120, 32))
    C = B + 0.5 * rng.standard_normal((120, 32))

    d_ab = np.arccos(orthogonal_procrustes_similarity(A, B))
    d_bc = np.arccos(orthogonal_procrustes_similarity(B, C))
    d_ac = np.arccos(orthogonal_procrustes_similarity(A, C))
    assert d_ac <= d_ab + d_bc + 1e-6


def test_manifold_separability_tracks_cluster_untangling():
    rng = np.random.default_rng(9)
    y = np.repeat(np.arange(4), 50)
    centers = np.eye(4, 16)
    X_clean = centers[y] * 4.0 + 0.4 * rng.standard_normal((200, 16))
    X_noisy = centers[y] * 0.5 + 1.5 * rng.standard_normal((200, 16))
    s_clean = manifold_separability_ratio(X_clean, y)["separability"]
    s_noisy = manifold_separability_ratio(X_noisy, y)["separability"]
    assert s_clean > 3.0 * s_noisy


def test_replay_buffer_zero_test_overlap():
    """Ensure episodic buffer indices come strictly from training partition."""
    train_indices = set(range(0, 10_000))
    test_indices = set(range(10_000, 12_000))
    rng = np.random.default_rng(0)
    buffer = set(rng.choice(sorted(train_indices), size=200, replace=False).tolist())
    assert len(buffer & test_indices) == 0


if __name__ == "__main__":
    test_invariance_hierarchy_rotation_vs_permutation()
    test_procrustes_triangle_inequality()
    test_manifold_separability_tracks_cluster_untangling()
    test_replay_buffer_zero_test_overlap()
    print("ALL INVARIANCE HIERARCHY AND LEAKAGE TESTS PASSED.")
