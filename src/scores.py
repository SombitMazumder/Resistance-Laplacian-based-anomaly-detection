"""Anomaly scoring functions and ranking evaluation metrics.

All scoring functions follow the convention: HIGHER score = MORE anomalous.
Includes the paper's exploratory heuristic, its unsigned diagnostic counterpart,
IPR-weighted multi-mode spectral localization scores for both the resistance
Laplacian and ordinary Laplacian, weighted-degree baseline, and two-sided
resistance deviation (MAD) diagnostic.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .resistance import ResistanceResult


def compute_ipr(eigvecs: np.ndarray) -> np.ndarray:
    """Compute Inverse Participation Ratio IPR(v) = sum_u v(u)^4 per column."""
    V = np.asarray(eigvecs, dtype=np.float64)
    if V.ndim == 1:
        return np.array([float(np.sum(V ** 4))], dtype=np.float64)
    return np.sum(V ** 4, axis=0)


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
    rho_vals: np.ndarray, W_eigvecs: np.ndarray, k: int = 10
) -> Tuple[np.ndarray, np.ndarray]:
    """Primary eigenvalue- and IPR-weighted spectral localization score on R_lap.

    Computes s_IPR^(k)(v) = sum_{j=1}^k rho_j * IPR(w_j) * w_j(v)^2 using the
    top-k eigenpairs (rho_1, w_1), ..., (rho_k, w_k) of the resistance Laplacian.

    Parameters
    ----------
    rho_vals : np.ndarray
        Resistance-Laplacian eigenvalues sorted descending, shape (m,) with m >= 1.
    W_eigvecs : np.ndarray
        Resistance-Laplacian eigenvectors sorted by descending eigenvalue,
        shape (n, m) with m >= 1.
    k : int, default=10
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


def score_ipr_laplacian(
    lam_vals: np.ndarray, U_eigvecs: np.ndarray, k: int = 10
) -> Tuple[np.ndarray, np.ndarray]:
    """Ordinary Laplacian baseline using inverse-eigenvalue- and IPR-weighted localization.

    Computes s_IPR_L^(k)(v) = sum_{j=2}^{k+1} (1 / lambda_j) * IPR(u_j) * u_j(v)^2
    using the k smallest nonzero eigenpairs (lambda_2, u_2), ..., (lambda_{k+1}, u_{k+1}) of L.

    Parameters
    ----------
    lam_vals : np.ndarray
        Positive Laplacian eigenvalues sorted ascending, shape (m,) with m >= 1.
    U_eigvecs : np.ndarray
        Nonzero Laplacian eigenvectors sorted by ascending eigenvalue,
        shape (n, m) with m >= 1.
    k : int, default=10
        Number of lowest nonzero eigenpairs to aggregate.

    Returns
    -------
    scores : np.ndarray
        Anomaly score per vertex, shape (n,).
    iprs : np.ndarray
        Per-mode IPR values of shape (k_eff,).
    """
    lams = np.asarray(lam_vals, dtype=np.float64)
    U = np.asarray(U_eigvecs, dtype=np.float64)
    k_eff = max(1, min(int(k), U.shape[1], lams.shape[0]))
    lams_k = lams[:k_eff]
    U_k = U[:, :k_eff]
    iprs = compute_ipr(U_k)
    scores = (U_k ** 2) @ (iprs / lams_k)
    return scores, iprs


def score_degree(W: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Weighted degree baseline: s_deg(v) = 1 / (d_v + 1e-12)."""
    degrees = np.asarray(W, dtype=np.float64).sum(axis=1)
    return 1.0 / (degrees + float(eps))


def score_mad_delta(delta: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Two-sided resistance deviation diagnostic based on Median Absolute Deviation.

    s_MAD(v) = |delta_v - median(delta)| / (MAD(delta) + 1e-12).
    Sensitive to both globally remote vertices (delta_v >> 0) and globally
    central / bridge vertices (delta_v << 0).
    """
    d = np.asarray(delta, dtype=np.float64)
    med = float(np.median(d))
    mad = float(np.median(np.abs(d - med)))
    return np.abs(d - med) / (mad + float(eps))


def compute_all_scores(
    W: np.ndarray, res: ResistanceResult, k: int = 10
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Compute all 6 anomaly scores and per-mode IPR diagnostics for a graph.

    Returns
    -------
    scores_dict : dict of str -> np.ndarray
        Mapping from method name to vertex anomaly score array.
    iprs_dict : dict of str -> np.ndarray
        Per-mode IPR arrays for `"R_lap"` and `"L"`.
    """
    w1 = res.W_all[:, 0]
    s_ipr_r, ipr_r = score_ipr_resistance(res.rho_all, res.W_all, k=k)
    s_ipr_l, ipr_l = score_ipr_laplacian(res.lam_pos, res.U_pos, k=k)

    scores_dict: Dict[str, np.ndarray] = {
        "s_orig": score_orig(w1),
        "|w_1|": score_w1_abs(w1),
        "s_IPR (R_lap)": s_ipr_r,
        "s_IPR (L)": s_ipr_l,
        "s_deg": score_degree(W),
        "s_MAD": score_mad_delta(res.delta),
    }
    iprs_dict: Dict[str, np.ndarray] = {
        "R_lap": ipr_r,
        "L": ipr_l,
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
