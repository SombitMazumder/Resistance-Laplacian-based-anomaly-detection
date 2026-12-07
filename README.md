# Resistance-Based Graph Anomaly Detection

A clean, reproducible Python repository for our graduate Applied Graph Theory project (**Project 3: Resistance-Based Graph Anomaly Detection**, by Sombit and Sagnik), building on the paper:

> Priyavrat Deshpande and Gargi Lather, *"Spectral properties of the resistance Laplacian with applications to data clustering and anomaly detection"*, arXiv:2609.04768 (2026).

---

## Research Question

> **Can effective resistance or the resistance Laplacian help identify structurally unusual vertices in a graph, and what kinds of anomalies can these methods detect—and miss?**

Given a connected, positive-weighted undirected graph $G = (V, E, W)$ with weighted Laplacian $L = D_W - W$ and Moore–Penrose pseudoinverse $L^\dagger$, the effective resistance between vertices $i$ and $j$ is

$$r_{ij} = (L^\dagger)_{ii} + (L^\dagger)_{jj} - 2(L^\dagger)_{ij}.$$

The **resistance Laplacian** is defined as $\mathcal{R} = \operatorname{diag}(R\mathbf{1}) - R$, which admits the canonical decomposition (Deshpande & Lather, Theorem 2.4):

$$\mathcal{R} = 2L^\dagger + 2n\bar{d}\,P + n\,P\Delta P, \qquad \delta_v = (L^\dagger)_{vv} - \frac{1}{n}\operatorname{tr}(L^\dagger), \qquad \Delta = \operatorname{diag}(\delta).$$

This project systematically investigates when the leading spectrum of $\mathcal{R}$ exposes globally isolated or structurally anomalous vertices, compares resistance-based anomaly scores against ordinary Laplacian and local weighted-degree baselines, and documents both successes and failure modes (exponential resistance blow-up, single-vector starvation, density-mismatch false positives, bridge-point negative results, and high-dimensional concentration).

---

## Repository Structure

```text
Resistance-Laplacian-based-anomaly-detection/
├── README.md                                  # Project overview and setup
├── requirements.txt                           # Python dependencies
├── src/
│   ├── __init__.py                            # Public package exports
│   ├── resistance.py                          # L, L†, R, R_lap, delta_v, eigendecomposition, unit checks
│   ├── graph_builders.py                      # Symmetric k-NN builders (Gaussian & length-wise) + 8 synthetic datasets
│   └── scores.py                              # Anomaly scores (s_orig, |w_1|, s_IPR on R_lap & L, s_deg, s_MAD) & metrics
├── notebooks/
│   ├── 01_gaussian_weights_geometric.ipynb    # Study 1: Gaussian-weighted k-NN graphs on geometric datasets
│   ├── 02_length_weights_geometric.ipynb      # [Planned] Study 2: Length-wise (1/d) k-NN graphs
│   ├── 03_structural_anomalies_sbm.ipynb      # [Planned] Study 3: Structural anomalies in SBM / unweighted networks
│   └── 04_real_world_case_study.ipynb         # [Planned] Study 4: Real-world network / tabular case study
├── results/
│   └── figures/                               # Generated PNG figures from notebooks
└── report/                                    # Project report artifacts
```

---

## Anomaly Scores Studied

All scores are oriented so that **higher = more anomalous**:

| Score | Formula | Role |
| :--- | :--- | :--- |
| `s_orig` | $\max_u \|w_1(u)\| - \|w_1(v)\|$ | Paper's exploratory heuristic (Section 3.4) |
| `\|w_1\|` | $\|w_1(v)\|$ | Diagnostic exposing sign/inversion behavior when $w_1$ localizes on an extreme outlier |
| `s_IPR^(k) (R_lap)` | $\sum_{j=1}^{k} \operatorname{IPR}(w_j)\,w_j(v)^2$, where $\operatorname{IPR}(w_j)=\sum_u w_j(u)^4$ | Primary multi-mode IPR-weighted localization score on top-$k$ eigenvectors of $\mathcal{R}$ |
| `s_IPR^(k) (L)` | $\sum_{j=2}^{k+1} \operatorname{IPR}(u_j)\,u_j(v)^2$ | Ordinary Laplacian spectral baseline (smallest $k$ nonzero modes of $L$) |
| `s_deg` | $1 / (d_v + 10^{-12})$ | Local weighted-degree baseline |
| `s_MAD` | $\|\delta_v - \operatorname{median}(\delta)\| / (\operatorname{MAD}(\delta) + 10^{-12})$ | Two-sided resistance deviation diagnostic (sensitive to both remote and bridge vertices) |

---

## Quick Start

### 1. Install Dependencies

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run Mathematical Verification Checks

```bash
python -c "from src.resistance import verify_resistance_math; verify_resistance_math(verbose=True)"
```

This verifies (to tolerance $10^{-9}$):
- Foster's theorem $\sum_{\{i,j\}\in E} w_{ij} r_{ij} = n - 1$
- Exact closed-form effective resistances on $K_n$, $P_n$, and $C_n$
- Symmetry, $\mathcal{R}\mathbf{1} = \mathbf{0}$, positive semidefiniteness, canonical decomposition $\mathcal{R} = 2L^\dagger + 2n\bar{d}P + nP\Delta P$, and the spectral-energy identity $\sum_{j=1}^{n-1}\rho_j w_j(v)^2 = t_v$
- Inverse participation ratio bounds $1/n \le \|w_j\|_4^4 \le 1$

### 3. Run Study 1 Notebook

```bash
jupyter notebook notebooks/01_gaussian_weights_geometric.ipynb
```

Or execute headless via `nbconvert`:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_gaussian_weights_geometric.ipynb
```

Generated figures are saved to `results/figures/`.
