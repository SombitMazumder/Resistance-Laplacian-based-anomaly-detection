"""Symmetric k-NN graph builders and synthetic geometric anomaly dataset suite.

Supports both Gaussian similarity weights and length-wise (1 / distance) weights,
with minimal MST component bridging to guarantee a connected graph and well-defined L†.
Includes 8 deterministic synthetic geometric benchmarks covering non-convex manifolds,
multi-scale outliers, density mismatch, micro-clusters, anisotropy, bridge points,
and high-dimensional concentration.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.spatial.distance import cdist
from sklearn.datasets import make_circles, make_moons


def build_knn_graph(
    X: np.ndarray,
    k: int = 8,
    weight_mode: str = "gaussian",
    sigma: Optional[float] = None,
    eps: float = 1e-8,
    bridge_disconnected: bool = True,
    warn_on_bridge: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Build a symmetric weighted k-NN graph from point cloud X.

    Two vertices i and j are connected if either is among the other's k nearest
    Euclidean neighbors. If the resulting symmetric k-NN graph is disconnected
    and `bridge_disconnected=True`, components are minimally bridged by adding
    the shortest inter-component edges from the Euclidean Minimum Spanning Tree.

    Parameters
    ----------
    X : np.ndarray
        Data matrix of shape (n, d).
    k : int, default=8
        Number of nearest neighbors per vertex (excluding self).
    weight_mode : {"gaussian", "length"}, default="gaussian"
        Edge weighting scheme:
        - "gaussian": w_ij = exp(-||x_i - x_j||^2 / (2 * sigma^2))
        - "length":   w_ij = 1 / (||x_i - x_j|| + eps)
    sigma : float, optional
        Gaussian kernel bandwidth. If None and weight_mode == "gaussian",
        defaults to the median pairwise Euclidean distance over symmetric k-NN edges.
    eps : float, default=1e-8
        Small positive floor for length-wise weights 1 / (d + eps).
    bridge_disconnected : bool, default=True
        If True, minimally connect disconnected k-NN components via MST edges.
    warn_on_bridge : bool, default=False
        If True, emit a RuntimeWarning whenever MST bridging edges are added.

    Returns
    -------
    W : np.ndarray
        Symmetric nonnegative (n, n) edge weight matrix with zero diagonal.
    info : dict
        Graph construction metadata: `sigma`, `weight_mode`, `k`, `n_edges`,
        `n_components_raw`, and `n_bridged_edges`.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"X must be a 2D array; got shape {X_arr.shape}.")
    n = X_arr.shape[0]
    if n < 2:
        raise ValueError(f"Need at least 2 points; got n={n}.")
    if not (1 <= k < n):
        raise ValueError(f"k must satisfy 1 <= k < n ({n}); got k={k}.")
    if weight_mode not in ("gaussian", "length"):
        raise ValueError(f"weight_mode must be 'gaussian' or 'length'; got {weight_mode!r}.")

    dist_mat = cdist(X_arr, X_arr, metric="euclidean")
    np.fill_diagonal(dist_mat, np.inf)

    # Directed k-NN mask, then symmetrize (mutual OR union: here union as specified)
    knn_idx = np.argpartition(dist_mat, kth=k - 1, axis=1)[:, :k]
    directed_adj = np.zeros((n, n), dtype=bool)
    row_idx = np.arange(n)[:, None]
    directed_adj[row_idx, knn_idx] = True
    adj = directed_adj | directed_adj.T
    np.fill_diagonal(adj, False)

    # Restore exact zero diagonal on distance matrix
    np.fill_diagonal(dist_mat, 0.0)

    # Check connectivity and minimally bridge via MST if needed
    n_comp_raw, labels = connected_components(adj, directed=False)
    n_bridged = 0
    if n_comp_raw > 1:
        if not bridge_disconnected:
            raise ValueError(
                f"Symmetric {k}-NN graph is disconnected ({n_comp_raw} components). "
                "Increase k or set bridge_disconnected=True."
            )
        mst = minimum_spanning_tree(dist_mat).toarray()
        mst_rows, mst_cols = np.nonzero(mst > 0.0)
        # Sort MST edges by Euclidean length and add only those merging distinct components
        order = np.argsort(dist_mat[mst_rows, mst_cols])
        parent = list(range(n))

        def _find(u: int) -> int:
            while parent[u] != u:
                parent[u] = parent[parent[u]]
                u = parent[u]
            return u

        # Initialize union-find from existing k-NN components
        comp_rep: Dict[int, int] = {}
        for v in range(n):
            c = int(labels[v])
            if c not in comp_rep:
                comp_rep[c] = v
            parent[v] = comp_rep[c]

        for idx in order:
            u = int(mst_rows[idx])
            v = int(mst_cols[idx])
            ru, rv = _find(u), _find(v)
            if ru != rv:
                parent[ru] = rv
                adj[u, v] = True
                adj[v, u] = True
                n_bridged += 1
                if n_bridged == n_comp_raw - 1:
                    break

        if warn_on_bridge:
            warnings.warn(
                f"Symmetric {k}-NN graph had {n_comp_raw} components; "
                f"added {n_bridged} minimal MST bridge edge(s).",
                RuntimeWarning,
                stacklevel=2,
            )

    upper_i, upper_j = np.triu_indices(n, k=1)
    edge_mask = adj[upper_i, upper_j]
    edge_dists = dist_mat[upper_i[edge_mask], upper_j[edge_mask]]

    used_sigma: Optional[float] = None
    if weight_mode == "gaussian":
        if sigma is None:
            used_sigma = float(np.median(edge_dists))
            if used_sigma <= 0.0:
                used_sigma = float(np.mean(edge_dists[edge_dists > 0.0])) if np.any(edge_dists > 0.0) else 1.0
        else:
            used_sigma = float(sigma)
            if used_sigma <= 0.0:
                raise ValueError(f"sigma must be positive; got {used_sigma}.")
        weights = np.exp(-(edge_dists ** 2) / (2.0 * (used_sigma ** 2)))
    else:
        weights = 1.0 / (edge_dists + float(eps))

    W = np.zeros((n, n), dtype=np.float64)
    W[upper_i[edge_mask], upper_j[edge_mask]] = weights
    W = W + W.T

    info: Dict[str, Any] = {
        "sigma": used_sigma,
        "weight_mode": weight_mode,
        "k": int(k),
        "n_edges": int(np.sum(edge_mask)),
        "n_components_raw": int(n_comp_raw),
        "n_bridged_edges": int(n_bridged),
    }
    return W, info


# ---------------------------------------------------------------------------
# Synthetic Geometric Dataset Suite
# ---------------------------------------------------------------------------


def _append_outliers(
    X_normal: np.ndarray, X_outliers: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Concatenate normal and outlier points with a binary anomaly mask (1 = outlier)."""
    X = np.vstack([X_normal, X_outliers]).astype(np.float64)
    y = np.concatenate(
        [
            np.zeros(X_normal.shape[0], dtype=int),
            np.ones(X_outliers.shape[0], dtype=int),
        ]
    )
    return X, y


def make_two_moons_outliers(
    n_samples: int = 200, noise: float = 0.07, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Two non-convex moons plus 3 distant spatial outliers (including 1 extreme outlier).

    Reproduces the qualitative regime of Figure 9 in Deshpande & Lather (2026),
    exposing exponential effective-resistance blow-up under Gaussian k-NN weights.
    """
    X_norm, _ = make_moons(n_samples=n_samples, noise=noise, random_state=seed)
    rng = np.random.default_rng(seed + 101)
    # 1 very distant outlier (top-left) + 2 moderately distant outliers (top-right, bottom-right)
    base_outliers = np.array(
        [
            [-1.25, 1.25],  # very distant outlier -> exponential delta_v blow-up
            [2.05, 1.05],   # moderate-far outlier
            [2.05, -0.88],  # moderate-far outlier
        ],
        dtype=np.float64,
    )
    jitter = rng.normal(0.0, 0.025, size=base_outliers.shape)
    return _append_outliers(X_norm, base_outliers + jitter)


def make_multiscale_blobs(
    n_samples: int = 200, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Two dense Gaussian blobs plus 1 extreme outlier and 2 moderate outliers.

    Designed to expose single-vector starvation, where the leading resistance-Laplacian
    eigenvector w_1 dumps nearly all its L2 mass on the single extreme outlier.
    """
    rng = np.random.default_rng(seed)
    n1 = n_samples // 2
    n2 = n_samples - n1
    c1 = rng.normal(loc=[-1.05, 0.0], scale=0.38, size=(n1, 2))
    c2 = rng.normal(loc=[1.05, 0.0], scale=0.38, size=(n2, 2))
    X_norm = np.vstack([c1, c2])

    base_outliers = np.array(
        [
            [-2.20, 1.75],  # extreme outlier near left blob (triggers single-vector starvation)
            [2.30, 1.05],   # moderate outlier 1 near right blob
            [2.30, -1.05],  # moderate outlier 2 near right blob
        ],
        dtype=np.float64,
    )
    jitter = rng.normal(0.0, 0.025, size=base_outliers.shape)
    return _append_outliers(X_norm, base_outliers + jitter)


def make_unequal_density_blobs(
    n_samples: int = 200, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """One tight blob (sigma=0.3) and one loose blob (sigma=1.5) plus 2 outliers.

    False-positive stress test for a global Gaussian bandwidth sigma: the tight blob
    pulls median sigma downward, causing peripheral points of the loose blob to
    receive exponentially small edge weights.
    """
    rng = np.random.default_rng(seed)
    n1 = n_samples // 2
    n2 = n_samples - n1
    tight = rng.normal(loc=[-2.0, 0.0], scale=0.30, size=(n1, 2))
    loose = rng.normal(loc=[2.4, 0.0], scale=1.50, size=(n2, 2))
    X_norm = np.vstack([tight, loose])

    base_outliers = np.array(
        [
            [-2.0, 1.85],  # isolated above the tight blob
            [-3.9, -1.05], # isolated left of the tight blob
        ],
        dtype=np.float64,
    )
    jitter = rng.normal(0.0, 0.05, size=base_outliers.shape)
    return _append_outliers(X_norm, base_outliers + jitter)


def make_concentric_circles_outliers(
    n_samples: int = 220, noise: float = 0.05, factor: float = 0.45, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Two concentric rings plus 2 interior outliers and 2 exterior outliers.

    Tests non-convex manifold topology and compares interior isolation (surrounded
    by the inner ring) against exterior isolation (far outside the outer ring).
    """
    X_norm, _ = make_circles(
        n_samples=n_samples, noise=noise, factor=factor, random_state=seed
    )
    rng = np.random.default_rng(seed + 202)
    base_outliers = np.array(
        [
            [-0.06, 0.05],   # interior outlier 1
            [0.07, -0.06],   # interior outlier 2
            [1.18, 1.02],    # exterior outlier 1
            [-1.20, -1.00],  # exterior outlier 2
        ],
        dtype=np.float64,
    )
    jitter = rng.normal(0.0, 0.015, size=base_outliers.shape)
    return _append_outliers(X_norm, base_outliers + jitter)


def make_blobs_microcluster(
    n_samples: int = 200, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Two dense Gaussian blobs plus a tight 4-node anomalous micro-cluster.

    The 4 anomalous vertices are mutually close (high internal similarity, partially
    fooling local degree) but collectively separated from the normal blobs, inducing
    a localized resistance-Laplacian eigenmode with IPR ~ 1/4.
    """
    rng = np.random.default_rng(seed)
    n1 = n_samples // 2
    n2 = n_samples - n1
    c1 = rng.normal(loc=[-1.15, 0.0], scale=0.45, size=(n1, 2))
    c2 = rng.normal(loc=[1.15, 0.0], scale=0.45, size=(n2, 2))
    X_norm = np.vstack([c1, c2])

    # Tight 4-node micro-cluster placed well away from both blobs
    micro_offsets = np.array(
        [
            [-0.045, -0.04],
            [0.045, -0.04],
            [-0.04, 0.045],
            [0.04, 0.045],
        ],
        dtype=np.float64,
    )
    micro_center = np.array([0.0, 2.00], dtype=np.float64)
    micro_jitter = rng.normal(0.0, 0.01, size=micro_offsets.shape)
    X_outliers = micro_center + micro_offsets + micro_jitter
    return _append_outliers(X_norm, X_outliers)


def make_anisotropic_outliers(
    n_samples: int = 200, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Two elongated elliptical clusters plus 3 off-minor-axis outliers.

    Outliers sit relatively close to cluster centroids in raw Euclidean distance
    but clearly off the stretched cluster manifolds, testing geometric anisotropy
    and small algebraic connectivity lambda_2.
    """
    rng = np.random.default_rng(seed)
    n1 = n_samples // 2
    n2 = n_samples - n1

    # Generate isotropic blobs, stretch along x, then rotate by 28 degrees
    z1 = rng.normal(loc=[0.0, 0.0], scale=[1.0, 1.0], size=(n1, 2))
    z2 = rng.normal(loc=[0.0, 0.0], scale=[1.0, 1.0], size=(n2, 2))
    scale = np.array([1.30, 0.19], dtype=np.float64)
    c1 = np.column_stack([z1[:, 0] * scale[0], -0.85 + z1[:, 1] * scale[1]])
    c2 = np.column_stack([z2[:, 0] * scale[0], 0.85 + z2[:, 1] * scale[1]])

    theta = np.deg2rad(28.0)
    rot = np.array(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]],
        dtype=np.float64,
    )
    X_norm = np.vstack([c1, c2]) @ rot.T

    # 3 strictly exterior off-minor-axis outliers in unrotated frame, then rotated identically
    base_outliers_unrot = np.array(
        [
            [1.4, 2.1],     # exterior off-minor-axis outlier above upper cluster
            [-0.4, 2.00],   # off minor axis above upper cluster
            [0.4, -2.00],   # off minor axis below lower cluster
        ],
        dtype=np.float64,
    )
    jitter = rng.normal(0.0, 0.025, size=base_outliers_unrot.shape)
    X_outliers = (base_outliers_unrot + jitter) @ rot.T
    return _append_outliers(X_norm, X_outliers)


def make_multiscale_microclusters(
    n_samples: int = 200, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Two dense Gaussian blobs plus two tight 4-node micro-clusters at different scales.

    Both 4-node micro-clusters are strictly globally remote (delta_v > 0) while
    having high internal connectivity that fools local weighted degree. Placing
    one micro-cluster farther ([0.0, 2.25]) and one closer ([0.0, -1.75]) tests
    multi-mode spectral localization against single-vector starvation in w_1.
    """
    rng = np.random.default_rng(seed)
    n1 = n_samples // 2
    n2 = n_samples - n1
    c1 = rng.normal(loc=[-1.15, 0.0], scale=0.45, size=(n1, 2))
    c2 = rng.normal(loc=[1.15, 0.0], scale=0.45, size=(n2, 2))
    X_norm = np.vstack([c1, c2])

    micro_offsets = np.array(
        [
            [-0.04, -0.04],
            [0.04, -0.04],
            [-0.04, 0.04],
            [0.04, 0.04],
        ],
        dtype=np.float64,
    )
    far_center = np.array([0.0, 2.25], dtype=np.float64)
    near_center = np.array([0.0, -1.75], dtype=np.float64)
    far_cluster = far_center + micro_offsets + rng.normal(0.0, 0.01, size=micro_offsets.shape)
    near_cluster = near_center + micro_offsets + rng.normal(0.0, 0.01, size=micro_offsets.shape)
    X_outliers = np.vstack([far_cluster, near_cluster])
    return _append_outliers(X_norm, X_outliers)


def make_high_dim_blobs_outliers(
    n_samples: int = 250, n_features: int = 20, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Two 20-dimensional Gaussian blobs plus 4 multi-scale outliers.

    Tests high-dimensional distance concentration and whether Gaussian weights and
    effective resistance degrade as ambient dimension grows.
    """
    rng = np.random.default_rng(seed)
    n1 = n_samples // 2
    n2 = n_samples - n1

    mu1 = np.zeros(n_features, dtype=np.float64)
    mu2 = np.zeros(n_features, dtype=np.float64)
    mu1[0] = -2.2
    mu2[0] = 2.2

    c1 = rng.normal(loc=mu1, scale=1.0, size=(n1, n_features))
    c2 = rng.normal(loc=mu2, scale=1.0, size=(n2, n_features))
    X_norm = np.vstack([c1, c2])

    # 4 multi-scale outliers along orthogonal directions (moderate to far radii in 20D)
    radii = [5.8, 6.8, 8.0, 9.8]
    outliers = []
    for idx, r in enumerate(radii):
        direction = rng.normal(size=n_features)
        direction /= np.linalg.norm(direction)
        anchor = mu1 if idx % 2 == 0 else mu2
        outliers.append(anchor + r * direction)
    X_outliers = np.vstack(outliers)
    return _append_outliers(X_norm, X_outliers)


GEOMETRIC_DATASETS: Dict[str, Callable[..., Tuple[np.ndarray, np.ndarray]]] = {
    "two_moons": make_two_moons_outliers,
    "multiscale_blobs": make_multiscale_blobs,
    "unequal_density_blobs": make_unequal_density_blobs,
    "concentric_circles": make_concentric_circles_outliers,
    "blobs_microcluster": make_blobs_microcluster,
    "anisotropic_outliers": make_anisotropic_outliers,
    "multiscale_microclusters": make_multiscale_microclusters,
    "high_dim_blobs_20d": make_high_dim_blobs_outliers,
}
