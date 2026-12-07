"""Anomaly scoring functions and ranking evaluation metrics.

All scoring functions follow the convention: HIGHER score = MORE anomalous.
Includes the paper's exploratory heuristic, its unsigned diagnostic counterpart,
eigenvalue- and IPR-weighted multi-mode spectral localization on the resistance
Laplacian (default k = 5), resistance-metric Local Outlier Factor (RLOF), a
convex combination of RLOF and IPR(R_lap), and a local weighted-degree baseline.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor

from .resistance import ResistanceResult


def compute_ipr(eigvecs: np.ndarray) -> np.ndarray:
    """Compute Inverse Participation Ratio IPR(v) = sum_u v(u)^4 per column."""
    V = np.asarray(eigvecs, dtype=np.float64)
    if V.ndim == 1:
        return np.array([float(np.sum(V ** 4))], dtype=np.float64)
    return np.sum(V ** 4, axis=0)


def _log_minmax_normalize(values: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Monotonically scale a nonnegative score vector to [0, 1] using log1p + min-max."""
    v = np.asarray(values, dtype=np.float64)
    shifted = np.maximum(v - float(np.min(v)), 0.0)
    logged = np.log1p(shifted)
    hi = float(np.max(logged))
    if hi <= eps:
        return np.zeros_like(logged)
    return logged / hi


def score_orig(w1: np.ndarray) -> np.ndarray:
    """Paper's exploratory heuristic: s_orig(v) = max_u |w_1(u)| - |w_1(v)|.

    Higher values indicate smaller coordinate magnitude in the leading
    resistance-Laplacian eigenvector w_1.
    """
    abs_w1 = np.abs(np.asarray(w1, dtype=np.float64))
    return float(np.max(abs_w1)) - abs_w1


def score_w1_abs(w1: np.ndarray) -> np.ndarray:
    """Diagnostic score: s_{|w_1|}(v) = |w_1(v)|.

    Exposes the inversion phenomenon when w_1 strongly localizes onto an
    extreme outlier rather than spreading across the bulk graph.
    """
    return np.abs(np.asarray(w1, dtype=np.float64))


def score_ipr_resistance(
    rho_vals: np.ndarray, W_eigvecs: np.ndarray, k: int = 5
) -> Tuple[np.ndarray, np.ndarray]:
    """Eigenvalue- and IPR-weighted spectral localization score on R_lap.

    Computes s_IPR^(k)(v) = sum_{j=1}^k rho_j * IPR(w_j) * w_j(v)^2 using the
    top-k eigenpairs (rho_1, w_1), ..., (rho_k, w_k) of the resistance Laplacian.

    Parameters
    ----------
    rho_vals : np.ndarray
        Resistance-Laplacian eigenvalues sorted descending, shape (m,) with m >= 1.
    W_eigvecs : np.ndarray
        Resistance-Laplacian eigenvectors sorted by descending eigenvalue,
        shape (n, m) with m >= 1.
    k : int, default=5
        Number of leading eigenpairs to aggregate.

    Returns
    -------
    scores : np.ndarray
        Anomaly score per vertex, shape (n,).
    iprs : np.ndarray
        Per-mode IPR values of shape (k_eff,) for spectral diagnostics.
    """
    rhos = np.asarray(rho_vals, dtype=np.float64)
    V = np.asarray(W_eigvecs, dtype=np.float64)
    k_eff = max(1, min(int(k), V.shape[1], rhos.shape[0]))
    rhos_k = rhos[:k_eff]
    V_k = V[:, :k_eff]
    iprs = compute_ipr(V_k)
    scores = (V_k ** 2) @ (rhos_k * iprs)
    return scores, iprs


def score_resistance_lof(R: np.ndarray, n_neighbors: int = 10) -> np.ndarray:
    """Local Outlier Factor (LOF) computed directly on the effective resistance metric R.

    Because effective resistance R is a true graph metric, LOF compares each
    vertex's local resistance reachability density against its resistance-nearest
    neighbors, adapting naturally to unequal cluster densities.

    Parameters
    ----------
    R : np.ndarray
        Symmetric nonnegative (n, n) effective resistance matrix with zero diagonal.
    n_neighbors : int, default=10
        Number of neighbors in resistance distance for LOF density estimation.

    Returns
    -------
    scores : np.ndarray
        Positive LOF scores (higher = more anomalous; normal vertices ~ 1.0).
    """
    R_clean = np.maximum(np.asarray(R, dtype=np.float64), 0.0)
    R_clean = 0.5 * (R_clean + R_clean.T)
    np.fill_diagonal(R_clean, 0.0)
    n = R_clean.shape[0]
    k_eff = max(1, min(int(n_neighbors), n - 1))
    lof = LocalOutlierFactor(n_neighbors=k_eff, metric="precomputed")
    lof.fit(R_clean)
    return -lof.negative_outlier_factor_.astype(np.float64)


def score_rlof_ipr_combo(
    R: np.ndarray,
    rho_vals: np.ndarray,
    W_eigvecs: np.ndarray,
    k: int = 5,
    n_neighbors: int = 10,
    alpha: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convex combination of Resistance-LOF and eigenvalue-weighted IPR(R_lap).

    Computes:
        s_combo(v) = alpha * norm(s_RLOF(v)) + (1 - alpha) * norm(s_IPR^(k)(v))
    where both component scores are monotonically scaled to [0, 1] via log1p
    min-max normalization so neither exponential resistance blow-up nor raw
    scale mismatch dominates the convex combination.

    Parameters
    ----------
    R : np.ndarray
        Effective resistance matrix of shape (n, n).
    rho_vals : np.ndarray
        Resistance-Laplacian eigenvalues sorted descending.
    W_eigvecs : np.ndarray
        Resistance-Laplacian eigenvectors sorted descending.
    k : int, default=5
        Number of leading resistance-Laplacian eigenpairs for s_IPR^(k).
    n_neighbors : int, default=10
        Neighborhood size for Resistance-LOF.
    alpha : float, default=0.5
        Convex weight in [0, 1] on Resistance-LOF (1 - alpha on s_IPR^(k)).

    Returns
    -------
    s_combo : np.ndarray
        Combined anomaly score in [0, 1], shape (n,).
    s_rlof : np.ndarray
        Raw Resistance-LOF score, shape (n,).
    s_ipr : np.ndarray
        Raw eigenvalue-weighted IPR(R_lap) score, shape (n,).
    iprs : np.ndarray
        Per-mode IPR values of shape (k_eff,).
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1]; got {alpha}.")
    s_rlof = score_resistance_lof(R, n_neighbors=n_neighbors)
    s_ipr, iprs = score_ipr_resistance(rho_vals, W_eigvecs, k=k)
    s_rlof_norm = _log_minmax_normalize(s_rlof)
    s_ipr_norm = _log_minmax_normalize(s_ipr)
    s_combo = float(alpha) * s_rlof_norm + (1.0 - float(alpha)) * s_ipr_norm
    return s_combo, s_rlof, s_ipr, iprs


def score_degree(W: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Weighted degree baseline: s_deg(v) = 1 / (d_v + 1e-12)."""
    degrees = np.asarray(W, dtype=np.float64).sum(axis=1)
    return 1.0 / (degrees + float(eps))


def compute_all_scores(
    W: np.ndarray,
    res: ResistanceResult,
    k: int = 5,
    lof_neighbors: int = 10,
    alpha: float = 0.5,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Compute all 6 anomaly scores and per-mode IPR diagnostics for a graph.

    Returns
    -------
    scores_dict : dict of str -> np.ndarray
        Mapping from method name to vertex anomaly score array:
        `s_orig`, `|w_1|`, `s_IPR (R_lap)`, `s_RLOF`, `s_RLOF+IPR`, `s_deg`.
    iprs_dict : dict of str -> np.ndarray
        Per-mode IPR array for `"R_lap"` (top k modes).
    """
    w1 = res.W_all[:, 0]
    s_combo, s_rlof, s_ipr_r, ipr_r = score_rlof_ipr_combo(
        res.R,
        res.rho_all,
        res.W_all,
        k=k,
        n_neighbors=lof_neighbors,
        alpha=alpha,
    )

    scores_dict: Dict[str, np.ndarray] = {
        "s_orig": score_orig(w1),
        "|w_1|": score_w1_abs(w1),
        "s_IPR (R_lap)": s_ipr_r,
        "s_RLOF": s_rlof,
        "s_RLOF+IPR": s_combo,
        "s_deg": score_degree(W),
    }
    iprs_dict: Dict[str, np.ndarray] = {
        "R_lap": ipr_r,
    }
    return scores_dict, iprs_dict


def evaluate_scores(y_true: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    """Evaluate an anomaly score vector against binary ground-truth labels.

    Parameters
    ----------
    y_true : np.ndarray
        Binary ground-truth mask (1 = anomaly, 0 = normal).
    scores : np.ndarray
        Continuous anomaly scores (higher = more anomalous).

    Returns
    -------
    metrics : dict of str -> float
        Dictionary containing:
        - `precision_at_m`: Precision in the top m = sum(y_true) ranked vertices.
        - `pr_auc`: Average precision (area under Precision-Recall curve).
        - `roc_auc`: Area under ROC curve.
        - `separation_ratio`: min_{v in anom} s(v) / (max_{u not in anom} s(u) + 1e-12).
    """
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    if y.shape != s.shape:
        raise ValueError(f"y_true shape {y.shape} does not match scores shape {s.shape}.")
    m = int(np.sum(y == 1))
    if m == 0 or m == len(y):
        raise ValueError("y_true must contain both normal (0) and anomalous (1) vertices.")

    top_m_idx = np.argsort(-s, kind="mergesort")[:m]
    precision_at_m = float(np.sum(y[top_m_idx] == 1) / m)
    pr_auc = float(average_precision_score(y, s))
    roc_auc = float(roc_auc_score(y, s))

    min_anom = float(np.min(s[y == 1]))
    max_norm = float(np.max(s[y == 0]))
    separation_ratio = float(min_anom / (max_norm + 1e-12))

    return {
        "precision_at_m": precision_at_m,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "separation_ratio": separation_ratio,
    }
