"""Mathematical invariance hierarchy and manifold geometry metrics for continual learning.

Implements three metrics spanning the representational invariance hierarchy:
1. Unbiased Linear CKA (rotation + isotropic-scaling invariant; Kornblith et al. 2019)
2. Orthogonal Procrustes / Kendall Shape Similarity (proper metric; Williams et al. 2021)
3. Soft Matching Score & Distance (permutation-invariant, rotation-sensitive; Khosla & Williams 2024)

Plus top-k principal subspace rotation angles and class-manifold separability ratios.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def unbiased_linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Unbiased linear CKA (Song et al. 2012 / Kornblith et al. 2019).

    Invariant to orthogonal rotations, isotropic scaling, and translations.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    n = X.shape[0]
    if n < 4:
        raise ValueError(f"Unbiased CKA requires N >= 4 samples, got {n}")

    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)

    K = Xc @ Xc.T
    L = Yc @ Yc.T
    np.fill_diagonal(K, 0.0)
    np.fill_diagonal(L, 0.0)

    def _hsic(A: np.ndarray, B: np.ndarray) -> float:
        sum_a = A.sum()
        sum_b = B.sum()
        row_a = A.sum(axis=1)
        row_b = B.sum(axis=1)
        term1 = float(np.sum(A * B))
        term2 = float((sum_a * sum_b) / ((n - 1) * (n - 2)))
        term3 = float((2.0 / (n - 2)) * np.dot(row_a, row_b))
        return (term1 + term2 - term3) / (n * (n - 3))

    hsic_xy = _hsic(K, L)
    hsic_xx = _hsic(K, K)
    hsic_yy = _hsic(L, L)
    if hsic_xx <= 1e-12 or hsic_yy <= 1e-12:
        return 0.0
    return float(np.clip(hsic_xy / np.sqrt(hsic_xx * hsic_yy), 0.0, 1.0))


def orthogonal_procrustes_similarity(X: np.ndarray, Y: np.ndarray) -> float:
    """Normalized Orthogonal Procrustes shape similarity in [0, 1] (Williams et al. 2021).

    Computes max_{Q^T Q = I} <X_n Q, Y_n>_F = ||X_n^T Y_n||_*.
    Angular Kendall shape distance is arccos(similarity), which satisfies the triangle inequality.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    nx = np.linalg.norm(Xc, ord="fro")
    ny = np.linalg.norm(Yc, ord="fro")
    if nx <= 1e-12 or ny <= 1e-12:
        return 0.0
    Xn = Xc / nx
    Yn = Yc / ny
    s = np.linalg.svd(Xn.T @ Yn, compute_uv=False)
    return float(np.clip(np.sum(s), 0.0, 1.0))


def soft_matching_score(X: np.ndarray, Y: np.ndarray) -> float:
    """Soft Matching correlation score s_T (Khosla & Williams 2024).

    Permutation-invariant across units, strictly rotation-sensitive.
    For equal-width layers (D1 == D2), the transportation polytope optimum lies
    at an extreme permutation (Birkhoff-von Neumann), solved exactly via
    linear_sum_assignment on centered unit-norm neuron tuning curves.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.shape[0] != Y.shape[0]:
        raise ValueError(f"Sample count mismatch: {X.shape[0]} vs {Y.shape[0]}")
    if X.shape[1] != Y.shape[1]:
        raise ValueError(
            f"Expected equal-width layers for exact Birkhoff assignment, got {X.shape[1]} vs {Y.shape[1]}"
        )

    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    nx = np.linalg.norm(Xc, axis=0, keepdims=True)
    ny = np.linalg.norm(Yc, axis=0, keepdims=True)

    # Active neurons normalized to unit sphere; dead (constant) neurons stay zero vector
    Xu = np.divide(Xc, nx, out=np.zeros_like(Xc), where=nx > 1e-12)
    Yu = np.divide(Yc, ny, out=np.zeros_like(Yc), where=ny > 1e-12)

    corr = Xu.T @ Yu  # (D, D) neuron-by-neuron Pearson correlation matrix
    row_ind, col_ind = linear_sum_assignment(-corr)
    score = float(np.mean(corr[row_ind, col_ind]))
    return float(np.clip(score, -1.0, 1.0))


def principal_subspace_angle_deg(X: np.ndarray, Y: np.ndarray, k: int = 10) -> float:
    """Mean principal angle (degrees) between top-k sample subspaces of X and Y.

    0 deg = identical dominant data subspace; 90 deg = orthogonal.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)

    k_eff = min(k, Xc.shape[0] - 1, Xc.shape[1], Yc.shape[1])
    ux, _, _ = np.linalg.svd(Xc, full_matrices=False)
    uy, _, _ = np.linalg.svd(Yc, full_matrices=False)
    s = np.linalg.svd(ux[:, :k_eff].T @ uy[:, :k_eff], compute_uv=False)
    angles_rad = np.arccos(np.clip(s, 0.0, 1.0))
    return float(np.degrees(np.mean(angles_rad)))


def manifold_separability_ratio(X: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Class-manifold signal-to-radius ratio (inspired by Sorscher/Chung manifold geometry).

    Higher ratio = cleaner, better-untangled class manifolds.
    """
    X = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels)
    classes = np.unique(labels)
    if len(classes) < 2:
        return {"signal": 0.0, "radius": 0.0, "separability": 0.0}

    # Normalize global scale so ratio is scale-invariant across checkpoints
    Xc = X - X.mean(axis=0, keepdims=True)
    std_scale = float(np.sqrt(np.mean(np.sum(Xc ** 2, axis=1))))
    if std_scale <= 1e-12:
        return {"signal": 0.0, "radius": 0.0, "separability": 0.0}
    Xn = Xc / std_scale

    centroids = []
    radii = []
    for c in classes:
        pts = Xn[labels == c]
        mu = pts.mean(axis=0)
        rad = float(np.sqrt(np.mean(np.sum((pts - mu) ** 2, axis=1))))
        centroids.append(mu)
        radii.append(rad)

    centroids_arr = np.stack(centroids, axis=0)
    radii_arr = np.asarray(radii, dtype=np.float64)

    ratios = []
    dists = []
    for i in range(len(classes)):
        for j in range(i + 1, len(classes)):
            d = float(np.linalg.norm(centroids_arr[i] - centroids_arr[j]))
            r = float(np.sqrt(0.5 * (radii_arr[i] ** 2 + radii_arr[j] ** 2)))
            dists.append(d)
            ratios.append(d / max(r, 1e-8))

    return {
        "signal": float(np.mean(dists)),
        "radius": float(np.mean(radii_arr)),
        "separability": float(np.mean(ratios)),
    }


def align_2d_procrustes(ref_2d: np.ndarray, cur_2d: np.ndarray) -> np.ndarray:
    """Orthogonally align cur_2d onto ref_2d for smooth, consistent 2D visualization."""
    rc = ref_2d - ref_2d.mean(axis=0, keepdims=True)
    cc = cur_2d - cur_2d.mean(axis=0, keepdims=True)
    u, _, vt = np.linalg.svd(cc.T @ rc)
    R = u @ vt
    return cc @ R + ref_2d.mean(axis=0, keepdims=True)
