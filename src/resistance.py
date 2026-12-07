"""Core mathematical routines for effective resistance and the resistance Laplacian.

Implements the weighted graph Laplacian, its Moore-Penrose pseudoinverse,
effective resistance matrix, resistance transmission, resistance deviations,
resistance Laplacian eigendecomposition, and an automated mathematical
verification suite following Deshpande & Lather (2026).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
from scipy import linalg
from scipy.sparse import issparse
from scipy.sparse.csgraph import connected_components


@dataclass(frozen=True)
class ResistanceResult:
    """Container for spectral and effective-resistance quantities of a graph."""

    n: int
    L: np.ndarray
    L_pinv: np.ndarray
    lam_pos: np.ndarray
    U_pos: np.ndarray
    R: np.ndarray
    t: np.ndarray
    R_lap: np.ndarray
    delta: np.ndarray
    rho_all: np.ndarray
    W_all: np.ndarray
    rho_top: np.ndarray
    W_top: np.ndarray
    cond_L: float
    two_over_lambda2: float
    n_delta_max: float


def _as_validated_weight_matrix(W: np.ndarray, sym_tol: float = 1e-10) -> np.ndarray:
    """Validate and convert an undirected positive-weighted adjacency matrix."""
    W_arr = W.toarray() if issparse(W) else np.asarray(W, dtype=np.float64)
    if W_arr.ndim != 2 or W_arr.shape[0] != W_arr.shape[1]:
        raise ValueError(f"Weight matrix W must be square 2D; got shape {W_arr.shape}.")
    n = W_arr.shape[0]
    if n < 2:
        raise ValueError(f"Graph must have at least 2 vertices; got n={n}.")
    if not np.all(np.isfinite(W_arr)):
        raise ValueError("Weight matrix W contains NaN or infinite values.")
    if np.any(W_arr < -sym_tol):
        raise ValueError("Weight matrix W must be entrywise nonnegative.")
    if not np.allclose(W_arr, W_arr.T, atol=sym_tol, rtol=1e-10):
        raise ValueError("Weight matrix W must be symmetric.")

    W_clean = 0.5 * (W_arr + W_arr.T)
    W_clean = np.where(W_clean < 0.0, 0.0, W_clean)
    np.fill_diagonal(W_clean, 0.0)

    n_comp, _ = connected_components(W_clean > 0.0, directed=False)
    if n_comp != 1:
        raise ValueError(
            f"Graph must be connected (single connected component); found {n_comp} components."
        )
    return W_clean


def _canonicalize_eigenvector_signs(V: np.ndarray) -> np.ndarray:
    """Fix arbitrary eigenvector signs deterministically (largest-magnitude entry positive)."""
    V_out = V.copy()
    if V_out.size == 0:
        return V_out
    max_idx = np.argmax(np.abs(V_out), axis=0)
    signs = np.sign(V_out[max_idx, np.arange(V_out.shape[1])])
    signs[signs == 0.0] = 1.0
    return V_out * signs[None, :]


def weighted_laplacian(W: np.ndarray) -> np.ndarray:
    """Compute the weighted combinatorial Laplacian L = D_W - W for a connected graph.

    Parameters
    ----------
    W : np.ndarray
        Symmetric nonnegative (n, n) weight matrix of a connected undirected graph.

    Returns
    -------
    L : np.ndarray
        Symmetric positive semidefinite (n, n) weighted Laplacian matrix.
    """
    W_clean = _as_validated_weight_matrix(W)
    degrees = W_clean.sum(axis=1)
    L = np.diag(degrees) - W_clean
    return 0.5 * (L + L.T)


def laplacian_pseudoinverse(
    L: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Moore-Penrose pseudoinverse L† via symmetric eigendecomposition.

    Drops only the single trivial zero eigenvalue (lambda_1 ~ 0) corresponding
    to the constant eigenvector of a connected graph, preserving small positive
    eigenvalues accurately.

    Parameters
    ----------
    L : np.ndarray
        Symmetric (n, n) weighted Laplacian of a connected graph.

    Returns
    -------
    L_pinv : np.ndarray
        Symmetric (n, n) Moore-Penrose pseudoinverse L†.
    lam_pos : np.ndarray
        Positive Laplacian eigenvalues lambda_2 <= ... <= lambda_n of shape (n - 1,).
    U_pos : np.ndarray
        Corresponding unit-norm eigenvectors u_2, ..., u_n of shape (n, n - 1).
    """
    L_sym = 0.5 * (np.asarray(L, dtype=np.float64) + np.asarray(L, dtype=np.float64).T)
    eigvals, eigvecs = linalg.eigh(L_sym)

    if eigvals[1] <= 0.0:
        raise ValueError(
            f"Laplacian has non-positive second eigenvalue lambda_2={eigvals[1]:.3e}; "
            "graph is disconnected or numerically singular."
        )

    lam_pos = eigvals[1:]
    U_pos = _canonicalize_eigenvector_signs(eigvecs[:, 1:])

    L_pinv = (U_pos / lam_pos[None, :]) @ U_pos.T
    L_pinv = 0.5 * (L_pinv + L_pinv.T)
    return L_pinv, lam_pos, U_pos


def effective_resistance_matrix(L_pinv: np.ndarray) -> np.ndarray:
    """Compute the effective resistance matrix R with r_ij = L†_ii + L†_jj - 2 L†_ij.

    Enforces exact symmetry and zero diagonal.
    """
    diag = np.diag(L_pinv)
    R = diag[:, None] + diag[None, :] - 2.0 * L_pinv
    R = 0.5 * (R + R.T)
    np.fill_diagonal(R, 0.0)
    return R


def resistance_transmission_and_laplacian(
    R: np.ndarray, L_pinv: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute resistance transmission t, resistance Laplacian R_lap, and deviations delta.

    Parameters
    ----------
    R : np.ndarray
        Effective resistance matrix of shape (n, n).
    L_pinv : np.ndarray
        Laplacian Moore-Penrose pseudoinverse of shape (n, n).

    Returns
    -------
    t : np.ndarray
        Resistance transmission vector t_i = sum_j r_ij of shape (n,).
    R_lap : np.ndarray
        Resistance Laplacian R_lap = diag(R @ 1) - R of shape (n, n).
    delta : np.ndarray
        Resistance deviation vector delta_v = L†_vv - (1/n) tr(L†) of shape (n,).
    """
    n = R.shape[0]
    t = R.sum(axis=1)
    R_lap = np.diag(t) - R
    R_lap = 0.5 * (R_lap + R_lap.T)
    diag_pinv = np.diag(L_pinv)
    delta = diag_pinv - float(np.mean(diag_pinv))
    return t, R_lap, delta


def resistance_laplacian_spectrum(
    R_lap: np.ndarray, k: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute top-k largest eigenpairs (rho_j, w_j) of the resistance Laplacian R_lap.

    Parameters
    ----------
    R_lap : np.ndarray
        Symmetric positive semidefinite (n, n) resistance Laplacian.
    k : int, optional
        Number of largest eigenpairs to return. If None, returns all n - 1 nonzero
        eigenpairs sorted in descending order rho_1 >= rho_2 >= ... >= rho_{n-1}.

    Returns
    -------
    rhos : np.ndarray
        Top eigenvalues sorted descending.
    W_vecs : np.ndarray
        Corresponding unit-norm eigenvectors as columns, shape (n, k_eff).
    """
    R_sym = 0.5 * (R_lap + R_lap.T)
    eigvals, eigvecs = linalg.eigh(R_sym)

    # Reverse to descending order and drop the trivial zero mode (last after reversal)
    rhos_desc = eigvals[::-1][:-1]
    vecs_desc = _canonicalize_eigenvector_signs(eigvecs[:, ::-1][:, :-1])

    if k is None:
        return rhos_desc, vecs_desc
    k_eff = max(1, min(int(k), rhos_desc.shape[0]))
    return rhos_desc[:k_eff], vecs_desc[:, :k_eff]


def analyze_resistance_graph(W: np.ndarray, k: int = 10) -> ResistanceResult:
    """Run the full effective-resistance and resistance-Laplacian spectral pipeline.

    Parameters
    ----------
    W : np.ndarray
        Symmetric nonnegative (n, n) weight matrix of a connected undirected graph.
    k : int, default=10
        Number of leading eigenpairs of R_lap to expose in rho_top and W_top.

    Returns
    -------
    ResistanceResult
        Dataclass containing L, L†, Laplacian spectrum, R, t, R_lap, delta,
        resistance-Laplacian spectrum, and conditioning diagnostics.
    """
    L = weighted_laplacian(W)
    n = L.shape[0]
    L_pinv, lam_pos, U_pos = laplacian_pseudoinverse(L)
    R = effective_resistance_matrix(L_pinv)
    t, R_lap, delta = resistance_transmission_and_laplacian(R, L_pinv)
    rho_all, W_all = resistance_laplacian_spectrum(R_lap, k=None)
    k_eff = max(1, min(int(k), rho_all.shape[0]))

    cond_L = float(lam_pos[-1] / lam_pos[0])
    two_over_lambda2 = float(2.0 / lam_pos[0])
    n_delta_max = float(n * np.max(delta))

    return ResistanceResult(
        n=n,
        L=L,
        L_pinv=L_pinv,
        lam_pos=lam_pos,
        U_pos=U_pos,
        R=R,
        t=t,
        R_lap=R_lap,
        delta=delta,
        rho_all=rho_all,
        W_all=W_all,
        rho_top=rho_all[:k_eff],
        W_top=W_all[:, :k_eff],
        cond_L=cond_L,
        two_over_lambda2=two_over_lambda2,
        n_delta_max=n_delta_max,
    )


def verify_resistance_math(
    tol: float = 1e-9, verbose: bool = False
) -> List[Dict[str, Any]]:
    """Run automated mathematical assertions verifying resistance-Laplacian identities.

    Checks (all to tolerance `tol`):
    1. Foster's theorem: sum_{{i,j} in E} w_ij * r_ij = n - 1.
    2. Closed-form resistances on K_n, P_n, and C_n.
    3. Symmetry of R and R_lap, nullspace R_lap @ 1 = 0, PSD spectrum of R_lap.
    4. Spectral-energy identity: sum_{j=1}^{n-1} rho_j * w_j(v)^2 = t_v.
    5. Canonical decomposition (Theorem 2.4): R_lap = 2 L† + 2 n d_bar P + n P Delta P.
    6. Inverse participation ratio bounds: 1/n <= ||w_j||_4^4 <= 1.

    Parameters
    ----------
    tol : float, default=1e-9
        Numerical assertion tolerance.
    verbose : bool, default=False
        If True, print a formatted verification summary.

    Returns
    -------
    results : list of dict
        Structured check records suitable for constructing a summary table.
    """
    records: List[Dict[str, Any]] = []

    def _record(check: str, graph: str, err: float, passed: bool) -> None:
        records.append(
            {
                "check": check,
                "graph": graph,
                "max_error": float(err),
                "tolerance": float(tol),
                "passed": bool(passed),
            }
        )
        assert passed, f"Verification failed [{check} on {graph}]: error={err:.3e} > tol={tol:.1e}"

    def _check_general_identities(graph_name: str, W: np.ndarray) -> ResistanceResult:
        res = analyze_resistance_graph(W, k=min(10, W.shape[0] - 1))
        n = res.n

        # Foster's theorem: 0.5 * sum_{i,j} w_ij r_ij = n - 1
        foster_val = 0.5 * float(np.sum(W * res.R))
        foster_err = abs(foster_val - (n - 1))
        _record("Foster's theorem (sum w_ij r_ij = n - 1)", graph_name, foster_err, foster_err <= tol)

        # Symmetry of R and R_lap
        sym_err = max(
            float(np.max(np.abs(res.R - res.R.T))),
            float(np.max(np.abs(res.R_lap - res.R_lap.T))),
            float(np.max(np.abs(np.diag(res.R)))),
        )
        _record("Symmetry of R, R_lap & zero diag(R)", graph_name, sym_err, sym_err <= tol)

        # R_lap @ 1 = 0
        null_err = float(np.max(np.abs(res.R_lap @ np.ones(n))))
        _record("Nullspace identity (R_lap @ 1 = 0)", graph_name, null_err, null_err <= tol)

        # PSD spectrum of R_lap
        full_eigs = linalg.eigvalsh(res.R_lap)
        min_eig = float(np.min(full_eigs))
        psd_err = max(0.0, -min_eig)
        _record("PSD spectrum of R_lap (min eig >= 0)", graph_name, psd_err, min_eig >= -tol)

        # Spectral-energy identity: sum_{j=1}^{n-1} rho_j w_j(v)^2 = t_v
        energy_lhs = (res.W_all ** 2) @ res.rho_all
        energy_err = float(np.max(np.abs(energy_lhs - res.t)))
        _record("Spectral-energy identity (sum rho_j w_j^2 = t)", graph_name, energy_err, energy_err <= tol)

        # Canonical decomposition (Theorem 2.4): R_lap = 2 L† + 2 n d_bar P + n P Delta P
        P = np.eye(n) - np.ones((n, n)) / n
        d_bar = float(np.trace(res.L_pinv)) / n
        T = P @ np.diag(res.delta) @ P
        R_lap_canon = 2.0 * res.L_pinv + 2.0 * n * d_bar * P + n * T
        canon_err = float(np.max(np.abs(res.R_lap - R_lap_canon)))
        _record("Canonical decomposition (Theorem 2.4)", graph_name, canon_err, canon_err <= tol)

        # IPR bounds: 1/n <= ||w_j||_4^4 <= 1
        iprs = np.sum(res.W_all ** 4, axis=0)
        low_viol = max(0.0, float((1.0 / n) - np.min(iprs)))
        high_viol = max(0.0, float(np.max(iprs) - 1.0))
        ipr_err = max(low_viol, high_viol)
        _record("IPR bounds (1/n <= ||w_j||_4^4 <= 1)", graph_name, ipr_err, ipr_err <= tol)

        return res

    # 1. Complete graph K_12: r_ij = 2 / n for i != j
    n_k = 12
    W_k = nx.to_numpy_array(nx.complete_graph(n_k), dtype=np.float64)
    res_k = _check_general_identities(f"Complete K_{n_k}", W_k)
    R_k_exact = (2.0 / n_k) * (np.ones((n_k, n_k)) - np.eye(n_k))
    err_k = float(np.max(np.abs(res_k.R - R_k_exact)))
    _record("Closed-form resistance (r_ij = 2/n)", f"Complete K_{n_k}", err_k, err_k <= tol)

    # 2. Path graph P_15: r_ij = |i - j|
    n_p = 15
    W_p = nx.to_numpy_array(nx.path_graph(n_p), dtype=np.float64)
    res_p = _check_general_identities(f"Path P_{n_p}", W_p)
    idx_p = np.arange(n_p)
    R_p_exact = np.abs(idx_p[:, None] - idx_p[None, :]).astype(np.float64)
    err_p = float(np.max(np.abs(res_p.R - R_p_exact)))
    _record("Closed-form resistance (r_ij = |i - j|)", f"Path P_{n_p}", err_p, err_p <= tol)

    # 3. Cycle graph C_14: r_ij = d * (n - d) / n
    n_c = 14
    W_c = nx.to_numpy_array(nx.cycle_graph(n_c), dtype=np.float64)
    res_c = _check_general_identities(f"Cycle C_{n_c}", W_c)
    idx_c = np.arange(n_c)
    diff_c = np.abs(idx_c[:, None] - idx_c[None, :])
    d_c = np.minimum(diff_c, n_c - diff_c).astype(np.float64)
    R_c_exact = d_c * (n_c - d_c) / n_c
    err_c = float(np.max(np.abs(res_c.R - R_c_exact)))
    _record("Closed-form resistance (r_ij = d(n-d)/n)", f"Cycle C_{n_c}", err_c, err_c <= tol)

    # 4. Random positive-weighted connected graph (n=25)
    rng = np.random.default_rng(42)
    n_w = 25
    G_w = nx.connected_watts_strogatz_graph(n_w, k=4, p=0.35, seed=42)
    W_rand = nx.to_numpy_array(G_w, dtype=np.float64)
    upper_i, upper_j = np.triu_indices(n_w, k=1)
    edge_mask = W_rand[upper_i, upper_j] > 0.0
    weights = np.exp(rng.uniform(-2.0, 2.0, size=int(np.sum(edge_mask))))
    W_weighted = np.zeros((n_w, n_w), dtype=np.float64)
    W_weighted[upper_i[edge_mask], upper_j[edge_mask]] = weights
    W_weighted = W_weighted + W_weighted.T
    _check_general_identities(f"Weighted WS(n={n_w})", W_weighted)

    if verbose:
        print(f"All {len(records)} verification checks passed (tol={tol:.1e}):")
        for rec in records:
            status = "PASS" if rec["passed"] else "FAIL"
            print(f"  [{status}] {rec['graph']:18s} | {rec['check']:45s} | err={rec['max_error']:.2e}")

    return records
