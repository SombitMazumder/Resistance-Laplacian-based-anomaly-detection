# Resistance-Based Graph Anomaly Detection — The Complete Plain-English & Technical Guide

> **Course:** Topics in Applied Graph Theory — **Project 3** (Sombit & Sagnik)  
> **Reference Paper:** Priyavrat Deshpande & Gargi Lather, *"Spectral properties of the resistance Laplacian with applications to data clustering and anomaly detection"* (arXiv:2609.04768, 2026)  
> **Repository:** `Resistance-Laplacian-based-anomaly-detection`

This guide walks through **everything** in our project so far—starting from everyday intuition, unpacking every mathematical object, dissecting every Python file and function, explaining the evolution of our anomaly scores, and summarizing all empirical findings from Study 1 (Gaussian weights) and Study 2 (Length-wise `1/d` weights).

---

## Table of Contents
1. [Motivation: Why Do We Need Effective Resistance for Anomaly Detection?](#1-motivation-why-do-we-need-effective-resistance-for-anomaly-detection)
2. [The Core Math — Explained in Plain English](#2-the-core-math--explained-in-plain-english)
3. [How We Turn Point Clouds Into Graphs (`src/graph_builders.py`)](#3-how-we-turn-point-clouds-into-graphs-srcgraph_builderspy)
4. [The Resistance Engine Dissected (`src/resistance.py`)](#4-the-resistance-engine-dissected-srcresistancepy)
5. [The 6 Anomaly Scores & 4 Metrics Dissected (`src/scores.py`)](#5-the-6-anomaly-scores--4-metrics-dissected-srcscorespy)
6. [How the Design Evolved (Why Every Change Was Made)](#6-how-the-design-evolved-why-every-change-was-made)
7. [The Notebooks & How Figures Are Generated](#7-the-notebooks--how-figures-are-generated)
8. [Empirical Findings So Far (Studies 1 & 2)](#8-empirical-findings-so-far-studies-1--2)
9. [What Our Best Scores Catch — and What They Still Miss](#9-what-our-best-scores-catch--and-what-they-still-miss)
10. [What Comes Next (Studies 3 & 4)](#10-what-comes-next-studies-3--4)
11. [Quick Glossary](#11-quick-glossary)

---

## 1. Motivation: Why Do We Need Effective Resistance for Anomaly Detection?

### The Everyday Analogy
Imagine a city road map where every person (or data point) is a house, and roads connect each house to its closest neighbors. Now ask: **Which houses are "anomalous" (isolated or structurally unusual)?**

- **The naive local check (Weighted Degree):** Walk up to a house and ask, *"How wide are the roads connected directly to your front door?"*
  - This catches a **hermit living alone in the desert** (long, skinny roads to everyone else).
  - **Where it fails completely:** Suppose **4 houses form a tiny isolated cult** far out in the desert, built right next to each other. Each of the 4 houses has 3 super-short, super-wide roads to its 3 cult buddies! If you only check a house's front door (local degree), every cult member looks completely normal.
- **The global electrical check (Effective Resistance):** Instead of only looking at front doors, imagine every road is an **electrical wire** (shorter/stronger similarity = thicker copper wire = higher conductance $w_{ij}$; longer/weaker similarity = thinner wire = higher resistance $1/w_{ij}$). Attach a battery between house $i$ and house $j$, push 1 amp of current through the entire city's road network, and measure the voltage needed: that voltage is the **effective resistance $r_{ij}$**.
  - Because electricity flows along **all possible routes simultaneously in parallel**, two houses inside the main city have **tiny** effective resistance (thousands of parallel paths!).
  - Meanwhile, even though the 4 cult houses have thick wires *between each other*, the **entire 4-house island** is only connected to the main city by thin, long desert wires. So the voltage needed to send electricity from *any* cult house to *any* city house is **enormous**!

### The Project 3 Research Question
From `project.pdf`:
> *"Can effective resistance or the resistance Laplacian help identify structurally unusual vertices in a graph, and what kinds of anomalies can these methods detect—and miss?"*

Our goal is **not** to pretend resistance beats everything blindly. Our goal is to test systematically where resistance-based spectral methods shine, where simple baselines like degree fail, where resistance itself breaks down, and how to fix those failure modes cleanly.

---

## 2. The Core Math — Explained in Plain English

Suppose we have a connected undirected graph on $n$ vertices with symmetric, nonnegative edge weights $W = (w_{ij})$ (zero on the diagonal; $w_{ij} > 0$ means a stronger/closer connection).

### Step 1: Weighted Laplacian ($L$) — The "Local Roughness Meter"
For each vertex $i$, its **weighted degree** is $d_i = \sum_{j=1}^n w_{ij}$, forming the diagonal matrix $D_W = \operatorname{diag}(d_1, \dots, d_n)$. The **weighted Laplacian** is:

$$L = D_W - W$$

- **Plain-English meaning:** If you assign a number $x_i$ to every vertex, then $x^\top L x = \frac{1}{2}\sum_{i,j} w_{ij}(x_i - x_j)^2$ measures how much $x$ jumps across *adjacent edges*.
- Because the graph is connected, $L$ has exactly **one zero eigenvalue** $\lambda_1 = 0$ (whose eigenvector is the flat all-ones vector $u_1 = \frac{1}{\sqrt{n}}\mathbf{1}$), and $n - 1$ positive eigenvalues:
  $$0 = \lambda_1 < \lambda_2 \le \lambda_3 \le \dots \le \lambda_n$$
- The smallest positive eigenvalue $\lambda_2$ is called the **algebraic connectivity** (Fiedler value): tiny $\lambda_2$ means the graph has a narrow bottleneck somewhere!

### Step 2: Moore–Penrose Pseudoinverse ($L^\dagger$) — Inverting $L$ Without Dividing by Zero
We cannot take the ordinary inverse $L^{-1}$ because $\lambda_1 = 0$. Instead, we invert all the *nonzero* eigenvalues and leave the zero direction alone:

$$L^\dagger = \sum_{j=2}^{n} \frac{1}{\lambda_j} u_j u_j^\top$$

- **Plain-English meaning:** $L^\dagger$ is the "electrical potential response matrix" of the network. Injecting current into vertex $i$ and draining it evenly across all vertices produces voltage $(L^\dagger)_{ii}$ at vertex $i$.

### Step 3: Effective Resistance Matrix ($R$)
The effective resistance between vertices $i$ and $j$ is:

$$r_{ij} = (L^\dagger)_{ii} + (L^\dagger)_{jj} - 2(L^\dagger)_{ij}$$

- **Key property:** $R$ is a **true mathematical distance metric** (symmetric, $r_{ii} = 0$, $r_{ij} > 0$ for $i \neq j$, and satisfies the triangle inequality $r_{ik} \le r_{ij} + r_{jk}$). That fact is what makes **Resistance-LOF (`s_RLOF`)** mathematically valid!

### Step 4: Resistance Centrality, Deviation ($\delta_v$), and Transmission ($t_v$)
Look at the diagonal entries of $L^\dagger$:
- **Resistance centrality:** $d_v^{\mathrm{res}} = (L^\dagger)_{vv}$
- **Average resistance centrality:** $\bar{d} = \frac{1}{n}\operatorname{tr}(L^\dagger)$
- **Resistance deviation:**
  $$\delta_v = (L^\dagger)_{vv} - \bar{d}$$
- **Resistance transmission:** $t_v = \sum_{j=1}^n r_{vj}$ (total effective resistance from vertex $v$ to *every* vertex in the graph). The paper proves the exact relation:
  $$t_v - \bar{t} = n\delta_v$$

**How to read $\delta_v$ instantly:**
- **$\delta_v > 0$ ("Globally Remote"):** Vertex $v$ is electrically far from the rest of the graph — an outlier, peripheral point, or stranded micro-cluster.
- **$\delta_v < 0$ ("Globally Accessible"):** Vertex $v$ is electrically central — a hub or a bridge connecting two communities.

### Step 5: The Resistance Laplacian ($\mathcal{R}$)
Just as the ordinary Laplacian is $\operatorname{diag}(W\mathbf{1}) - W$, the **resistance Laplacian** replaces edge weights $W$ with effective resistance distances $R$:

$$\mathcal{R} = \operatorname{diag}(R\mathbf{1}) - R = \operatorname{diag}(t_1, \dots, t_n) - R$$

- Like $L$, $\mathcal{R}$ is symmetric, positive semidefinite, and satisfies $\mathcal{R}\mathbf{1} = \mathbf{0}$.
- **Crucial flip:** For $L$, interesting structure lives in the **smallest** nonzero eigenvalues ($\lambda_2, \lambda_3, \dots$). For $\mathcal{R}$, interesting structure lives in the **largest** eigenvalues:
  $$\rho_1 \ge \rho_2 \ge \dots \ge \rho_{n-1} > \rho_n = 0$$
  with unit-norm eigenvectors $w_1, w_2, \dots, w_{n-1}$ ($\|w_j\|_2 = 1$).
- **Exact Spectral-Energy Identity:** For every vertex $v$,
  $$\sum_{j=1}^{n-1} \rho_j\, w_j(v)^2 = t_v$$
  That is, vertex $v$'s total resistance transmission $t_v$ is literally the sum of $\rho_j w_j(v)^2$ over all eigenmodes of $\mathcal{R}$!

### Step 6: The "Rosetta Stone" Equation — Canonical Decomposition (Theorem 2.4)
Deshpande & Lather (2026) prove that $\mathcal{R}$ splits cleanly into three pieces:

$$\mathcal{R} = \underbrace{2L^\dagger}_{\text{smooth Laplacian geometry}} \;+\; \underbrace{2n\bar{d}\,P}_{\text{constant shift on }\mathbf{1}^\perp} \;+\; \underbrace{n\,P\Delta P}_{\text{resistance-deviation spikes}}$$

where $P = I - \frac{1}{n}\mathbf{1}\mathbf{1}^\top$ projects onto vectors summing to zero and $\Delta = \operatorname{diag}(\delta_1, \dots, \delta_n)$.

When we ask *"What vector $w_1$ maximizes $w^\top \mathcal{R} w$?"* (Theorem 2.16), the constant shift $2n\bar{d}$ doesn't affect which vector wins, leaving a **tug-of-war**:

$$\max_{w \perp \mathbf{1},\; \|w\|_2 = 1} \left( \underbrace{2\,w^\top L^\dagger w}_{\text{max scale } \approx\, 2/\lambda_2} \;+\; \underbrace{n \sum_{v=1}^n \delta_v\, w(v)^2}_{\text{max scale } \approx\, n\delta_{\max}} \right)$$

This single **tug-of-war ratio** $\dfrac{n\delta_{\max}}{2/\lambda_2}$ explains almost everything we observe experimentally:
1. **Localized (Deviation-Dominated) Regime ($n\delta_{\max} \gg 2/\lambda_2$):** The second term wins by a landslide. To make $n\sum \delta_v w(v)^2$ huge, $w_1$ dumps nearly all of its energy directly onto the vertex (or micro-cluster) with the largest positive $\delta_v$! *(Happens on all 8 datasets under Gaussian weights, where the ratio is $19\times$ to $111\times$.)*
2. **Smooth (Laplacian-Dominated) Regime ($2/\lambda_2 \gtrsim n\delta_{\max}$):** The first term wins. Now $w_1$ ignores outliers and behaves like a smooth cluster-splitting Fiedler vector! *(Happens on most datasets under $1/d$ length weights, where the ratio drops to $0.39\times$–$2.11\times$.)*

### Step 7: Inverse Participation Ratio (IPR) — "How Spiky Is an Eigenvector?"
Every eigenvector $w$ has total squared length $\sum_v w(v)^2 = 1$. Its **Inverse Participation Ratio** is the sum of fourth powers:

$$\mathrm{IPR}(w) = \sum_{v=1}^{n} w(v)^4 \;\in\; \left[\frac{1}{n},\; 1\right]$$

Think of $1 / \mathrm{IPR}(w)$ as **"how many vertices share this eigenvector"**:
- If $w$ sits on **1 single outlier** ($w = [1, 0, \dots, 0]$): $\mathrm{IPR}(w) = 1^4 = \mathbf{1.0}$ ($1 / \mathrm{IPR} = 1$ vertex).
- If $w$ splits evenly across a **4-node micro-cluster** ($w_v = \frac{1}{2}$ on 4 nodes): $\mathrm{IPR}(w) = 4 \times (\frac{1}{2})^4 = \mathbf{0.25}$ ($1 / \mathrm{IPR} = 4$ vertices).
- If $w$ spreads evenly across **all $n = 200$ vertices** ($w_v = \pm 1/\sqrt{200}$, a normal cluster mode): $\mathrm{IPR}(w) = \mathbf{0.005} = 1/n$ ($1 / \mathrm{IPR} = 200$ vertices).

So multiplying by $\mathrm{IPR}(w_j)$ automatically **silences** smooth, delocalized cluster modes ($\mathrm{IPR} \approx 0.005$) and **amplifies** localized anomaly modes ($\mathrm{IPR} \approx 0.25$–$0.99$)!

---

## 3. How We Turn Point Clouds Into Graphs (`src/graph_builders.py`)

### `build_knn_graph(X, k=8, weight_mode="gaussian", sigma=None, eps=1e-8, ...)`
Turns an $(n, d)$ table of coordinates `X` into a connected, symmetric weighted graph `(W, info)`:

1. **Compute distances:** Pairwise Euclidean distances via `scipy.spatial.distance.cdist(X, X)`.
2. **Find symmetric $k$-NN edges:** For every point $i$, find its $k = 8$ nearest neighbors (using fast `np.argpartition`), then connect $\{i, j\}$ if **either** $i$ is in $j$'s $k$-NN **or** $j$ is in $i$'s $k$-NN (symmetric union).
3. **Guarantee connectivity (Minimal MST Bridging):** What if the $k$-NN graph splits into 2 disconnected islands (like the inner ring and outer ring of `Concentric Circles`)? Effective resistance is undefined on disconnected graphs! So `build_knn_graph` checks `connected_components(adj)`. If there are $c > 1$ components, it computes the Euclidean **Minimum Spanning Tree (MST)** and uses a **Union-Find** loop to add the exact $c - 1$ shortest possible bridge edges needed to merge the components—nothing more.
4. **Assign edge weights:**
   - **`weight_mode="gaussian"` (Study 1):** Sets $\sigma = \operatorname{median}(\text{edge lengths})$ and weights every edge by
     $$w_{ij} = \exp\!\left(-\frac{\|x_i - x_j\|_2^2}{2\sigma^2}\right)$$
     *Effect:* Close edges get weight $\approx 1$; distant outlier edges drop off **super-exponentially** ($10^{-6}$ to $10^{-12}$).
   - **`weight_mode="length"` (Study 2):** Sets
     $$w_{ij} = \frac{1}{\|x_i - x_j\|_2 + 10^{-8}}$$
     *Effect:* No bandwidth $\sigma$ needed! Conductance decays gently ($1/d$), meaning electrical resistance of an edge equals its physical length $d_{ij}$.

### The 8 Synthetic Geometric Benchmarks (`GEOMETRIC_DATASETS`)
All 8 datasets are deterministic given `seed` and inject **strictly globally remote anomalies ($\delta_v > 0$)**:

| # | Dataset Key | Size ($n$, $m$) | What It Looks Like | What Specific Challenge It Tests |
| :-: | :--- | :---: | :--- | :--- |
| 1 | `two_moons` | 203, 3 | Two crescent moons + 1 very far & 2 moderate outliers | Paper Fig. 9 reproduction; non-convex manifold; exponential $\delta_v$ blow-up & `s_orig` inversion |
| 2 | `multiscale_blobs` | 203, 3 | Two dense blobs + 1 extreme & 2 moderate outliers | **Single-vector starvation**: extreme outlier hijacks 99.7% of $w_1$ |
| 3 | `unequal_density_blobs` | 202, 2 | 1 tight blob ($\sigma=0.3$) + 1 loose blob ($\sigma=1.5$) + 2 outliers | **Global scale trap**: loose cluster's normal fringes look isolated under a single global $\sigma$ |
| 4 | `concentric_circles` | 224, 4 | Inner & outer rings + 2 center (interior) & 2 far (exterior) outliers | Non-convex topology, MST bridging, interior vs. exterior isolation |
| 5 | `blobs_microcluster` | 204, 4 | Two dense blobs + **1 tight 4-node micro-cluster** | **Degree trap**: 4 buddies vouch for each other locally, completely fooling `s_deg` |
| 6 | `anisotropic_outliers` | 203, 3 | Two stretched, rotated elliptical strips + 3 exterior off-minor-axis outliers | Anisotropy: sparse ellipse tips compete with off-axis outliers |
| 7 | `multiscale_microclusters` | 208, 8 | Two dense blobs + **2 tight 4-node micro-clusters** (one farther, one closer) | Multi-scale collective anomalies: fools `s_deg` on both islands & stresses single-mode `w_1` |
| 8 | `high_dim_blobs_20d` | 254, 4 | Two 20-dimensional Gaussian blobs + 4 radial outliers | **Curse of dimensionality**: distances concentrate in 20D, shrinking contrast |

---

## 4. The Resistance Engine Dissected (`src/resistance.py`)

Every function has one clean job, with zero redundant eigendecompositions:

- **`_as_validated_weight_matrix(W)`**: Converts dense/sparse input to `float64`, checks squareness, symmetry, finiteness, nonnegativity, zeroes the diagonal, and confirms there is **exactly 1 connected component**.
- **`_canonicalize_eigenvector_signs(V)`**: Forces the largest-magnitude entry of every eigenvector column to be positive so plots never randomly flip sign across runs or machines.
- **`weighted_laplacian(W)`**: Returns symmetrized $L = D_W - W$.
- **`laplacian_pseudoinverse(L)`**: Runs `scipy.linalg.eigh(L)`, verifies $\lambda_2 > 0$, drops **only index 0** ($\lambda_1 = 0$), and computes $L^\dagger = (U_{\text{pos}} / \lambda_{\text{pos}}) U_{\text{pos}}^\top$.
  - **Why this matters:** A generic `np.linalg.pinv(L)` uses a tolerance cutoff (`rcond`) that can accidentally zero out legitimate small $\lambda_2 \approx 10^{-12}$ created by distant Gaussian outliers! Dropping only index 0 after checking connectivity is both exact and numerically safe.
- **`effective_resistance_matrix(L_pinv)`**: Computes $r_{ij} = L^\dagger_{ii} + L^\dagger_{jj} - 2L^\dagger_{ij}$ via vectorized NumPy broadcasting and enforces exact symmetry and zero diagonal.
- **`resistance_transmission_and_laplacian(R, L_pinv)`**: Computes $t = R\mathbf{1}$, $\mathcal{R} = \operatorname{diag}(t) - R$, and $\delta_v = (L^\dagger)_{vv} - \bar{d}$.
- **`resistance_laplacian_spectrum(R_lap, k)`**: Runs `scipy.linalg.eigh(R_lap)`, reverses to **descending** order ($\rho_1 \ge \dots \ge \rho_{n-1}$), drops the zero mode $\rho_n = 0$, canonicalizes signs, and returns the top-$k$ eigenpairs.
- **`analyze_resistance_graph(W, k)`**: Runs the full pipeline and packs all 16 arrays/diagnostics (`L`, `L_pinv`, `R`, `R_lap`, `delta`, spectra, `cond_L`, `two_over_lambda2`, `n_delta_max`) into an immutable `ResistanceResult` dataclass.
- **`verify_resistance_math(tol=1e-9)`**: Automated math self-test suite running **31 strict assertions** across Complete $K_{12}$, Path $P_{15}$, Cycle $C_{14}$, and a random heterogeneous weighted Watts–Strogatz graph ($n=25$):
  - Foster's theorem ($\sum_{\{i,j\}\in E} w_{ij} r_{ij} = n - 1$)
  - Closed-form $r_{ij}$ on $K_{12}$ ($2/n$), $P_{15}$ ($|i-j|$), and $C_{14}$ ($d(n-d)/n$)
  - Symmetry, zero diagonal, $\mathcal{R}\mathbf{1} = \mathbf{0}$, PSD spectrum
  - Spectral-energy identity ($\sum_{j=1}^{n-1} \rho_j w_j(v)^2 = t_v$)
  - Canonical decomposition ($\mathcal{R} = 2L^\dagger + 2n\bar{d}P + nP\Delta P$)
  - IPR bounds ($1/n \le \mathrm{IPR}(w_j) \le 1$)
  - **Result:** All **31/31 checks pass** with maximum numerical error $\le 3.74 \times 10^{-12}$.

---

## 5. The 6 Anomaly Scores & 4 Metrics Dissected (`src/scores.py`)

Every score follows one rule: **Higher score = More anomalous.**

### The 6 Anomaly Scores

1. **`s_orig` — Paper's Exploratory Heuristic (`score_orig`)**
   $$s_{\mathrm{orig}}(v) = \max_u |w_1(u)| - |w_1(v)|$$
   - *Idea:* Deshpande & Lather (Section 3.4) noticed isolated vertices had *small* $|w_1(v)|$ in one smooth regime, so they inverted $|w_1(v)|$.
   - *Reality:* Whenever $w_1$ localizes onto a remote outlier ($n\delta_{\max} \gg 2/\lambda_2$), $|w_1(v^*)| \approx 0.997$ is the **largest** entry, so `s_orig` gives the strongest outlier score `0` (putting it dead last!).

2. **`|w_1|` — Leading Resistance Eigenvector Magnitude (`score_w1_abs`)**
   $$s_{|w_1|}(v) = |w_1(v)|$$
   - *Idea:* Directly fixes the inversion bug in `s_orig`.
   - *Subtle superpower:* Even when 1 extreme outlier grabs $99.7\%$ of $w_1$, Theorem 2.5 ($x_v = \frac{c}{\delta_v - \lambda}$) keeps the tiny leftover entries on other vertices strictly ordered by $\delta_v$! So `|w_1|` often gets high rank-based PR-AUC even when secondary outliers are visually crushed near zero.

3. **`s_IPR (R_lap)` — Eigenvalue- & IPR-Weighted Spectral Localization (`score_ipr_resistance`, default `k = 5`)**
   $$s_{\mathrm{IPR}}^{(5)}(v) = \sum_{j=1}^{5} \rho_j \cdot \mathrm{IPR}(w_j) \cdot w_j(v)^2$$
   - *Idea:* Look across the top **$k = 5$** resistance eigenmodes (solving single-vector starvation!). Weight each mode $j$ by **both** its resistance eigenvalue $\rho_j$ (how important the mode is energetically) and its $\mathrm{IPR}(w_j)$ (how sharply localized the mode is).

4. **`s_RLOF` — Resistance-Based Local Outlier Factor (`score_resistance_lof`, default `n_neighbors = 10`)**
   - *Idea:* Run the classic **Local Outlier Factor (LOF)** directly on the **effective resistance metric $R$** (`LocalOutlierFactor(n_neighbors=10, metric="precomputed")`):
     1. Find vertex $v$'s $m = 10$ closest neighbors in effective resistance ($N_m(v)$) and its $m$-th resistance distance $d_m(v)$.
     2. Compute smoothed reachability distance $\mathrm{reach\text{-}dist}_m(v, u) = \max(d_m(u), r_{vu})$.
     3. Compute local resistance density $\mathrm{lrd}_m(v) = \left(\frac{1}{m}\sum_{u \in N_m(v)} \mathrm{reach\text{-}dist}_m(v, u)\right)^{-1}$.
     4. Take the density ratio against its neighbors:
        $$s_{\mathrm{RLOF}}(v) = \frac{1}{m} \sum_{u \in N_m(v)} \frac{\mathrm{lrd}_m(u)}{\mathrm{lrd}_m(v)}$$
   - *Why it's brilliant:*
     - Inside a **loose cluster**, both $v$ and its neighbors are loosely spaced, so the *ratio* stays $\approx 1.0$ (no false positives!).
     - Near a **tight cluster**, an outlier has much lower resistance density than its tight neighbors, so the ratio explodes ($\gg 1$)!
     - For a **4-node micro-cluster**, because $m = 10 > 4$, 6 of each node's 10 resistance-neighbors live in the faraway main bulk, so the entire 4-node island gets flagged!

5. **`s_RLOF+IPR` — Convex Combination of Resistance-LOF and Eigenvalue-Weighted IPR (`score_rlof_ipr_combo`, `alpha = 0.5`, `k = 5`)**
   $$s_{\mathrm{RLOF+IPR}}(v) = \alpha\,\widetilde{s}_{\mathrm{RLOF}}(v) + (1 - \alpha)\,\widetilde{s}_{\mathrm{IPR}}^{(5)}(v)$$
   - *How normalization works (`_log_minmax_normalize`):* Because Gaussian resistance scores can span 12 orders of magnitude ($10^2$ to $10^{14}$), raw linear scaling would crush moderate outliers to $0$. Instead, we apply `log1p(s - min(s))` divided by its maximum so both $\widetilde{s}_{\mathrm{RLOF}}$ and $\widetilde{s}_{\mathrm{IPR}}^{(5)}$ live cleanly on $[0, 1]$ while preserving separation gaps!
   - *Why combine them:* Blends **local resistance-density adaptiveness** (`s_RLOF`) with **global spectral localization** (`s_IPR (R_lap)`).

6. **`s_deg` — Weighted Degree Baseline (`score_degree`)**
   $$s_{\mathrm{deg}}(v) = \frac{1}{d_v + 10^{-12}}$$
   - *Idea:* Simplest possible local baseline ("small total edge weight = anomaly"). Fast and effective on lone spatial points, completely blind to collective micro-clusters.

### The 4 Evaluation Metrics (`evaluate_scores`)
- **`Precision@m`** ($m$ = true number of anomalies): If you only look at the top $m$ highest-scoring points, what fraction are true anomalies? (Direct operational accuracy.)
- **`PR-AUC`** (Average Precision — **our primary metric**): Measures ranking quality with laser focus on the top of the list. Essential when anomalies are rare ($1\%$–$4\%$ of points).
- **`ROC-AUC`**: Overall pairwise ranking quality. Much more forgiving than PR-AUC (5 false alarms out of 200 normal points still gives ROC-AUC $\approx 0.97$ even if `Precision@2 = 0`!).
- **`Separation Ratio`**: $\min_{v \in \text{anom}} s(v) \,/\, (\max_{u \notin \text{anom}} s(u) + 10^{-12})$. Greater than `1.0` means there exists a clean threshold separating **100%** of anomalies from **100%** of normal points.

---

## 6. How the Design Evolved (Why Every Change Was Made)

Tracking our iterative discoveries is one of the strongest parts of this project:

1. **Discovery 1 — Unweighted IPR Failed on Micro-Clusters:** Originally we tested unweighted $\sum_{j=1}^{10} \mathrm{IPR}(w_j) w_j(v)^2$. On `Blobs + 4-Node Micro-Cluster`, mode $w_1$ found the 4-node anomaly ($\mathrm{IPR} \approx 0.25 \implies \text{score} = 0.0625$), while modes $w_2 \dots w_{10}$ locked onto *single* normal Gaussian-tail fringe points ($\mathrm{IPR} \approx 1.0 \implies \text{score} = 1.00$), outvoting the true anomaly (`0.308` PR-AUC)!
   - **Fix:** Weight each mode by its eigenvalue $\rho_j$ ($\sum_{j=1}^k \rho_j \mathrm{IPR}(w_j) w_j(v)^2$). PR-AUC on `Blobs + 4-Node Micro-Cluster` immediately jumped from **`0.308` $\to$ `0.935`**!
2. **Discovery 2 — Cutting $k$ from 10 to 5 Reduced Noise:** Higher modes $w_6 \dots w_{10}$ mostly capture normal cluster-edge noise. Setting `k = 5` further improved `Multiscale Micro-Clusters` from `0.887` $\to$ **`0.969`** and raised overall `s_IPR (R_lap)` mean PR-AUC to `0.789`.
3. **Discovery 3 — All-Remote Geometric Suite:** We replaced `bridge_point_blobs` (globally central $\delta_v < 0$, better suited to SBM Study 3) with `multiscale_microclusters` (two 4-node islands at different distances) and moved the center point in `anisotropic_outliers` to the exterior, making Studies 1 & 2 a clean, consistent suite of strictly globally remote ($\delta_v > 0$) geometric anomalies.
4. **Discovery 4 — Adding `s_RLOF` & `s_RLOF+IPR` (Retiring `s_MAD` & `s_IPR (L)`):** Even after eigenvalue weighting, purely global scores struggled on `Unequal-Density Blobs` and `Anisotropic Clusters`. Introducing **Resistance-LOF** (`s_RLOF`) and its convex combination with `s_IPR^(5)(R_lap)` (`s_RLOF+IPR`) directly targeted density mismatch—and immediately became our **highest-scoring methods across the entire benchmark**!

---

## 7. The Notebooks & How Figures Are Generated

Both notebooks follow the exact same reproducible structure (`SEED = 42` for visual deep-dives; `SEEDS = 0..19` for the 20-seed benchmark; `K_NN = 8`, `K_MODES = 5`, `LOF_NEIGHBORS = 10`, `ALPHA_COMBO = 0.5`):

- **`notebooks/01_gaussian_weights_geometric.ipynb`** — Runs `verify_resistance_math()`, plots the 8-dataset gallery, tabulates conditioning & tug-of-war ratios, visualizes 4 deep-dive regimes, and runs the 20-seed benchmark under `weight_mode="gaussian"`. Saves 7 figures (`results/figures/01_*.png`).
- **`notebooks/02_length_weights_geometric.ipynb`** — Mirrors Notebook 01 with `weight_mode="length"` ($1/d$), plus a final diverging comparison heatmap plotting $\Delta\mathrm{PR\text{-}AUC} = \mathrm{PR\text{-}AUC}_{\text{length}} - \mathrm{PR\text{-}AUC}_{\text{gaussian}}$ (`results/figures/02_delta_length_vs_gaussian_prauc.png`). Saves 8 figures (`results/figures/02_*.png`).

**How figures are saved:** Both notebooks define `FIG_DIR = Path("../results/figures")` and call `fig.savefig(..., bbox_inches="tight")` in every plotting cell. Running a notebook top-to-bottom automatically refreshes all its PNGs in `results/figures/`.

---

## 8. Empirical Findings So Far (Studies 1 & 2)

### Study 1: Live 20-Seed Mean PR-AUC Under Gaussian Weights (`01_gaussian_benchmark_prauc.png`)

| Dataset | `s_orig` | `\|w_1\|` | `s_IPR (R_lap)` ($k=5$) | **`s_RLOF`** | **`s_RLOF+IPR`** | `s_deg` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Two Moons + Outliers | 0.010 | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| Multiscale Blobs | 0.010 | 0.982 | 0.978 | 0.981 | 0.981 | **0.986** |
| Unequal-Density Blobs | 0.033 | 0.418 | 0.351 | **0.526** | 0.437 | 0.450 |
| Concentric Circles | 0.011 | **1.000** | 0.871 | **1.000** | 0.902 | **1.000** |
| Blobs + 4-Node Micro-Cluster | 0.062 | 0.951 | 0.935 | **1.000** | 0.952 | 0.090 |
| Anisotropic Clusters | 0.013 | 0.350 | 0.410 | 0.622 | 0.511 | **0.679** |
| Multiscale Micro-Clusters | 0.022 | 0.970 | 0.969 | **0.978** | 0.969 | 0.147 |
| High-Dim Blobs (20D) | 0.010 | 0.792 | **0.797** | 0.788 | 0.792 | 0.793 |
| **Mean (All 8 Datasets)** | **0.021** | **0.808** | **0.789** | **0.862** | **0.818** | **0.643** |

*(Figures in `results/figures/`: `01_dataset_gallery.png`, `01_two_moons_gaussian.png`, `01_multiscale_blobs_gaussian.png`, `01_multiscale_ipr_spectrum.png`, `01_density_and_microcluster_gaussian.png`, `01_geometry_and_multiscale_mc_gaussian.png`, `01_gaussian_benchmark_prauc.png`.)*

### Headline Takeaways From Study 1
1. **`s_RLOF` is the #1 overall winner (`0.862` mean PR-AUC!)**, winning or tying 5 of the 8 benchmarks — including **perfect `1.000 ± 0.00`** on `Two Moons`, `Concentric Circles`, AND `Blobs + 4-Node Micro-Cluster`, plus jumping to **`0.526`** on `Unequal-Density Blobs` and **`0.622`** on `Anisotropic Clusters`!
2. **`s_RLOF+IPR` (`0.818`) is #2 overall**, strictly outperforming `|w_1|` (`0.808`), `s_IPR (R_lap)` (`0.789`), and crushing local degree `s_deg` (`0.643`).
3. **Every working resistance method decisively beats local degree `s_deg` (`0.643`):** Local degree completely collapses on both micro-cluster benchmarks (`0.090` and `0.147`), whereas resistance-based methods hit **`0.935`–`1.000`**!
4. **The paper's `s_orig` heuristic consistently inverts (`0.021`):** Confirms mathematically and empirically that $|w_1(v)|$ (not $\max|w_1| - |w_1(v)|$) points toward globally remote anomalies whenever $n\delta_{\max} \gg 2/\lambda_2$.

### Why Gaussian Weights Beat Length-Wise (`1/d`) Weights on Geometric Point Clouds (Study 2 Lesson)
At first glance, `1/d` length weights look cleaner because they drop $\operatorname{cond}(L)$ from $10^{13}$ down to $10^3$ and eliminate exponential $\delta_v$ blow-up. Yet for resistance-based spectral scores (`|w_1|`, `s_IPR`), `1/d` weights drop sharply on curved manifolds (`Two Moons`, `Concentric Circles`) and stretched clusters (`Anisotropic`).

**Why? Simple parallel-resistor physics!**
- Suppose an outlier is at distance $d = 2$, connected by $k = 8$ parallel `1/d` wires to a cluster. By Ohm's law for parallel resistors, its effective resistance to the cluster is only $\approx d / 8 = 0.25$!
- Meanwhile, walking from one tip of a moon or ellipse to the opposite tip takes many hops in series, creating a larger effective resistance *inside* the normal cluster than to the outlier!
- That drags the tug-of-war ratio $\frac{n\delta_{\max}}{2/\lambda_2}$ from $100\times$ (Gaussian) down to $0.39\times$–$2.11\times$ (Length), pushing $w_1$ back into the smooth Fiedler cluster-cut regime.
- *(Once you run Notebook 02 with the new `s_RLOF` and `s_RLOF+IPR`, check `02_delta_length_vs_gaussian_prauc.png` to see whether Resistance-LOF rescues `1/d` weights where global `|w_1|` and `s_IPR` struggled!)*

---

## 9. What Our Best Scores Catch — and What They Still Miss

### What `s_RLOF` and `s_RLOF+IPR` Excel At
- **Lone spatial outliers** on blobs and curved non-convex manifolds (interior and exterior).
- **Multi-scale outliers** (extreme + moderate simultaneously, with no single-vector starvation).
- **Collective micro-clusters** (4-node isolated islands where local degree fails completely).
- **Unequal-density & anisotropic anomalies** (where `s_RLOF` adapts via local resistance-density ratios, far outperforming pure global resistance scores).
- **High-dimensional radial outliers** (20D blobs).

### Honest Limitations (Important to Highlight in Your Final Report!)
1. **Globally central / bridge anomalies ($\delta_v < 0$):** A vertex connecting two otherwise separate communities has *low* effective resistance to both sides (globally accessible, not remote). Both `s_IPR (R_lap)` and `s_RLOF` look for high resistance / low density, so they will miss bridge vertices.
2. **Large anomalous communities (size $\ge$ `LOF_NEIGHBORS`):** If an anomalous group has $\ge 10$ tightly connected vertices, `s_RLOF` (with $m = 10$) will look purely inside the group and see uniform density, while `s_IPR` sees lower localization ($\mathrm{IPR} \le 1/10$).
3. **Computational cost ($O(n^3)$):** Computing dense $L^\dagger$, $R$, and eigendecomposing dense $\mathcal{R}$ costs $O(n^3)$ time and $O(n^2)$ memory—fast for $n \le 2{,}000$, but requires iterative/sketching approximations (noted in Deshpande & Lather, Section 4) for million-node networks.

---

## 10. What Comes Next (Studies 3 & 4)

- **Notebook 03 (`03_structural_anomalies_sbm.ipynb` — Planned):** Unweighted Stochastic Block Model (SBM) graphs with **degree-preserving structural anomalies** (bottleneck-tethered vertices, weakly attached cliques, and cross-community bridges). Here every vertex has essentially the same degree, so `s_deg` is blind by design and purely topological effective resistance takes center stage.
- **Notebook 04 (`04_real_world_case_study.ipynb` — Planned):** Real-world dataset/network case study validating interpretability, hyperparameter sensitivity (`k`, `LOF_NEIGHBORS`, `alpha`), and runtime scaling.

---

## 11. Quick Glossary

| Term | Plain-English Meaning |
| :--- | :--- |
| **Weighted Laplacian ($L$)** | $D_W - W$; measures local jumps across adjacent edges. |
| **Pseudoinverse ($L^\dagger$)** | Inverse of $L$ on the non-constant subspace $\mathbf{1}^\perp$; encodes electrical voltages. |
| **Effective Resistance ($r_{ij}$)** | Voltage needed to send 1 amp from $i$ to $j$ across *all* parallel paths in the graph. |
| **Resistance Deviation ($\delta_v$)** | $(L^\dagger)_{vv} - \bar{d}$; positive = globally remote, negative = globally central/bridge. |
| **Resistance Transmission ($t_v$)** | $\sum_j r_{vj}$; vertex $v$'s total effective resistance to the entire graph ($t_v - \bar{t} = n\delta_v$). |
| **Resistance Laplacian ($\mathcal{R}$)** | $\operatorname{diag}(R\mathbf{1}) - R$; global spectral counterpart to $L$ (top modes $\rho_1 \ge \rho_2 \ge \dots$). |
| **IPR ($\|w\|_4^4$)** | Spikiness of a unit eigenvector ($1/n$ = spread everywhere; $1/4$ = 4-node island; $1$ = 1-node spike). |
| **Single-Vector Starvation** | When one extreme outlier absorbs $\approx 99.8\%$ of $w_1$, visually crushing secondary outliers. |
| **Resistance-LOF (`s_RLOF`)** | Local Outlier Factor computed on the effective resistance metric $R$; adapts to unequal densities. |
| **Tug-of-War Ratio** | $(n\delta_{\max}) / (2/\lambda_2)$; tells whether $w_1$ localizes on anomalies ($\gg 1$) or splits clusters ($\lesssim 1$). |
| **PR-AUC** | Primary ranking score ($0$ to $1$); strongly rewards putting true anomalies at the very top of the list. |
