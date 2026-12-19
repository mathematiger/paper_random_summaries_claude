---
title: "CoCoNet: Convex Conformal Network for Multi-Dimensional Uncertainty Regions"
authors: ["Alireza Moradi", "Thomas Bruys", "Pascal Van Hentenryck", "Reza Zandehshahvar"]
year: 2026
venue: "arXiv preprint (arXiv:2610.24246 [stat.ML], v3 November 2026)"
link: "https://arxiv.org/abs/2610.24246"
added: 2026-12-19
category: "statistics/conformal-prediction"
tags: ["conformal-prediction", "multivariate-regression", "prediction-regions", "input-convex-neural-networks", "volume-minimization", "split-conformal", "robust-optimization", "learned-scores"]
---

# CoCoNet — learn a convex conformity score on a held-out split to make multivariate prediction regions small, then let split conformal restore the coverage guarantee

**Main reference:** [CoCoNet: Convex Conformal Network for Multi-Dimensional Uncertainty Regions — A. Moradi, T. Bruys, P. Van Hentenryck & R. Zandehshahvar (2026), arXiv:2610.24246](https://arxiv.org/abs/2610.24246) — Georgia Tech / NSF AI Institute AI4OPT. Read closely: Section 2 (the score-induced region, split calibration, and the learning problem with its convexity and point-inclusion constraints), Section 3.1 (the admissible score class: convex, nonnegative, zero at the zero residual) and Section 3.2 (encoder, the three-term loss, and the two score families, spline and ICNN). Read Table 1 and Fig. 3 slowly with the definitions IoU (overlap with the population-optimal 90% region, higher is better) and V/V* (volume relative to that optimum, lower is better). Read Table 2 and Fig. 4 with the metric `|C|^(1/p)`, the dimension-normalised size at ~90% coverage. Skim Appendix A (related work) and Appendix B (the coverage proof is the standard split-conformal argument; the convexity and boundedness proofs are short). Read Appendix C only if you implement it: it gives the volume gradients. Code (MIT): [github.com/AI4OPT/CoCoNet](https://github.com/AI4OPT/CoCoNet). Caveat on versions: the v3 full text was not readable when this entry was written (fetch limit), so the table numbers below come from an earlier HTML version; the v3 abstract reports slightly different headline numbers, flagged where they appear.

**Further reading:**
- [Minimum Volume Conformal Sets for Multivariate Regression — S. Braun, L. Aolaritei, M. I. Jordan & F. Bach (2025, rev. 2026), arXiv](https://arxiv.org/abs/2503.19068) — MVCS, the strongest baseline: minimum-volume norm balls (single or multi-norm) optimised jointly with the predictor, then conformalised. CoCoNet replaces "a learned norm ball" with "any learned convex score".
- [Input Convex Neural Networks — B. Amos, L. Xu & J. Z. Kolter (2017), ICML 2017](https://arxiv.org/abs/1609.07152) — the architecture behind CoCoNet-ICNN: nonnegative hidden-to-hidden weights plus convex, nondecreasing activations make the output convex in chosen inputs.
- [End-to-End Conformal Calibration for Optimization Under Uncertainty — C. Yeh, N. Christianson, A. Wu, A. Wierman & Y. Yue (2024), arXiv](https://arxiv.org/abs/2409.20534) — the decision-focused sibling: partially input-convex networks as conformal uncertainty sets, trained through the downstream robust optimisation loss (energy examples) instead of a volume loss.
- [Conformal Uncertainty Sets for Robust Optimization — C. Johnstone & B. Cox (2021), COPA 2021](https://arxiv.org/abs/2105.14957) — the "Global Ellipsoid" baseline: Mahalanobis distance as conformity score, motivated by robust optimisation.

**Why this matters** — In multivariate regression the conformity score fixes the *shape* of the prediction region, and the calibration step only fixes its *size*. Classic scores impose a shape (box from the max-residual, ellipsoid from Mahalanobis, norm ball), so when the residual distribution is skewed, rotated or polyhedral the region wastes volume. CoCoNet makes the score itself a learnable object, restricted to a class (convex, nonnegative, zero at zero residual) that keeps the region convex, bounded and containing the point prediction, which is what downstream robust optimisation wants. The transferable lesson: split the data so that an arbitrary, aggressively trained score lives on its own split; coverage then comes for free from calibration, and all learning effort goes into efficiency.

**Core ideas**

*The pipeline and why it has four splits.* Each seed splits the data into `D_pred` (25%), `D_score` (30%), `D_cal` (25%) and `D_test` (20%). An MLP point predictor `F` is trained on `D_pred` and frozen. The score is trained on `D_score` with residuals `r = y − F(x)`. Calibration uses `D_cal`:

```
C(x; τ)  = { y ∈ ℝ^p : S(x, y − F(x)) ≤ τ }                    score-induced region
s_i      = S(x_i, y_i − F(x_i)),   i ∈ D_cal  (n_cal points)
τ̂_α      = s_(k),   k = ⌈(n_cal + 1)(1 − α)⌉                    k-th smallest calibration score
1 − α ≤ P(Y ∈ C(X; τ̂_α)) ≤ 1 − α + 1/(n_cal + 1)                Prop. 1 (exchangeable, distinct scores)
```

`p` is the response dimension, `α` the miscoverage level (0.1 throughout). Because `F` and `S` never see `D_cal` or `D_test`, the calibration and test scores are exchangeable and the guarantee holds whatever loss trained `S`. The price is data: only a quarter of the data fits the predictor and a quarter calibrates. Separating `D_pred` from `D_score` also matters for efficiency, not validity: residuals on the predictor's own training data are too small, and a score fitted on them would be shaped for an optimistic error distribution (my reading of the design).

*The admissible score class (Section 3.1).* `S(x, ·)` must be convex, nonnegative, and satisfy `S(x, 0) = 0`. Consequences: every sublevel set `{r : S ≤ τ}` is convex; it contains `r = 0`, so `F(x) ∈ C(x; τ)` for every `τ ≥ 0` (point inclusion); and with a strictly convex term the set is bounded (Appendix B). Convexity is chosen for downstream use, not for statistics: a convex uncertainty set keeps robust optimisation tractable (maximising a linear cost over it is a convex problem) and is easy to interpret. The cost is that a multimodal residual distribution must be covered including the gap between modes, so nonconvex methods can be smaller there.

*Encoder.* `h_θ(x) = MLP([x, F(x)])`. The residual `r` bypasses the encoder and enters each score only affinely or through monotone convex maps, which is what preserves convexity in `r` while allowing arbitrary dependence on `x` (the region is locally adaptive).

*Variant 1: spline scores (polytopes).* An `x`-dependent rotation, then a separable, piecewise-linear convex function per rotated coordinate, combined by an `ℓ_q` norm:

```
Q(x)      = exp(K(h(x))),     K skew-symmetric  ⇒ Q orthogonal
z         = Q(x)ᵀ r
c̃_k       = softplus(a_k(h)),   c_k = ε_slope + Σ_{j≤k} c̃_j          nondecreasing slopes ⇒ convex
G_±(s)    = ∫_0^s c_±(t) dt                                          piecewise-linear, G(0) = 0
S(x, r)   = ‖ ( G_{j,+}([z_j]_+) + G_{j,−}([−z_j]_+) )_{j=1..p} ‖_q,   q ∈ {1, ∞}
```

`[·]_+` is the positive part; `+` and `−` branches have their own slopes, so the region can extend further in one direction than the other (asymmetry); `ε_slope > 0` keeps slopes positive (boundedness). `q = ∞` gives a rotated, asymmetric box; `q = 1` gives a rotated, asymmetric cross-polytope-like polytope. The matrix exponential of a skew-symmetric matrix is a smooth, unconstrained parameterisation of rotations, which is why it is used rather than, say, Gram–Schmidt. The paper states closed-form volumes for both spline variants. For `q = ∞` this is the product of per-axis extents `G_{j,+}^{-1}(τ) + G_{j,−}^{-1}(τ)` (rotation preserves volume); for `q = 1` with a single segment it is that product divided by `p!`; with several knots under `q = 1` the closed form is less obvious to me and I did not verify it.

*Variant 2: ICNN scores (general convex sets).* An input-convex network in `r`, conditioned on `h(x)`:

```
η_1 = φ( A_1(h) r + V_1 h + b_1 )
η_ℓ = φ( W_ℓ⁺ η_{ℓ−1} + A_ℓ(h) r + V_ℓ h + b_ℓ ),   ℓ = 2..L
G(x, r) = (w⁺)ᵀ η_L
S(x, r) = G(x, r) − G(x, 0) − ∇_r G(x, 0)ᵀ r + ε_ICNN ‖r‖²_2
```

`W⁺, w⁺ ≥ 0` elementwise, `φ` = softplus (convex, nondecreasing), `A_ℓ(h)` sign-free because `r` enters affinely. The last line is the key trick: subtracting the first-order Taylor expansion at 0 turns any convex `G` into a Bregman divergence from the origin, which is automatically `≥ 0` and `= 0` at `r = 0`; the small quadratic makes it strictly convex, hence bounded sublevel sets. This is how an unconstrained network output is forced into the admissible class without projections or penalties.

*Training loss.* With a fixed training level `τ_tr = 1`, a minibatch `B` of score-split residuals, and `σ` the sigmoid:

```
L       = L_size + λ_cov · L_cov + λ_miss · L_miss
L_size  = [ (1/|B|) Σ_i vol(C_θ(x_i; τ_tr)) ]^(1/p)               geometric size, dimension-normalised
L_cov   = [ Cov̂ − (1 − α) ]²,   Cov̂ = (1/|B|) Σ_i σ((τ_tr − S_θ(x_i, r_i)) / T)
L_miss  = (1/|B|) Σ_i ReLU( S_θ(x_i, r_i)/τ_tr − 1 )
```

`L_size` alone would shrink the region to a point; `L_cov` (a smoothed coverage indicator with temperature `T`; the code uses `σ(10(1 − S))`, i.e. `T = 0.1`) pulls the soft training coverage to `1 − α`; `L_miss` adds a hinge on how far outside the uncovered points lie, which gives gradient where the sigmoid saturates. Why the coverage term matters even though calibration fixes coverage afterwards (my inference): neither score family is positively homogeneous, so `{S ≤ τ̂}` is *not* a rescaled copy of `{S ≤ 1}`. Training optimises the shape at level 1; if calibration then picks a very different `τ̂`, the deployed shape is one that was never optimised. Holding training coverage near `1 − α` keeps `τ̂ ≈ 1`.

*Volume estimation.* For ICNN regions (and, by default on real data, for all multivariate regions, which keeps the comparison consistent), the code uses a whitened Monte Carlo estimator over random directions, doubling the number of directions (from about 2^15) until the size changes by less than 0.1%. My reading of what "directions" means: since the region is star-shaped around 0, `vol = vol(unit ball_p) · E_u[ρ(u)^p]` with `ρ(u)` the boundary distance along unit direction `u`, found by a line search; gradients then follow from implicit differentiation of `S(x, ρ u) = τ`, i.e. `∂ρ/∂θ = −∂_θ S / (uᵀ ∇_r S)`. Appendix C has the authors' version, which I could not read in full. Two consequences: training cost grows with the number of directions per point, and the `ρ^p` weighting makes the estimator high-variance as `p` grows. The paper goes up to `p = 16`; it does not show scaling beyond.

*Hyperparameters (from the code README; the paper text I saw does not list them).* Adam, gradient clipping 5, early-stopping patience 80, at most 400 epochs (ICNN) or 300 (splines). Tuned per (dataset, seed): spline knots ∈ {2, 4, 6, 8}, spline batch size ∈ {32, 64, 128}, ICNN encoder width ∈ {[64, 32], [256, 128]}, `λ = γ · (reference scale)` with `γ_miss ∈ {0.01, 0.03, 1, 10}` and `γ_cov ∈ {0, 0.1, 1}`; the winner is the candidate with the smallest validation size that meets coverage. Caveat: which split serves as "validation" is not stated where I looked. If it is `D_score`, coverage is untouched; if it were `D_cal`, the selection would leak into calibration and Prop. 1 would no longer apply exactly. Also not stated: whether baselines got a comparable tuning budget.

*Results: synthetic geometry recovery (Table 1, Fig. 3).* Four 2D residual shapes with a known population-optimal 90% region. Triangle IoU: ICNN 0.85, Spline-ℓ1 0.64, MVCS 0.58. Trapezoid IoU: ICNN 0.83, Spline-ℓ1 0.73. Rectangle: Spline-ℓ∞ is best (0.90), ICNN 0.86, as it should be, since the ℓ∞ spline *is* a rotated box. Ellipsoid: Global Ellipsoid and MVCS 0.97, ICNN 0.94. So the flexible model loses a little when the right parametric shape is available and wins clearly when none is. Reporting inconsistency: for the ellipsoid, the text gives 0.97 and 0.96 for MVCS and the ellipsoidal method, which does not match the table.

*Results: 30 real tasks (Table 2, Fig. 4).* `p` from 2 to 16 (Argoverse2 variants, QM9, QM7b, SARCOS, Beijing AQ, ENB, Household Power, BDG2, OES10/97, Communities Crime, Knee Contact Force, and others), metric `|C|^(1/p)` at ~90% coverage, five seeds. The v3 abstract: CoCoNet-ICNN has mean rank 1.70 over 8 methods and is first on 20 of 30 tasks. The earlier version's table: ICNN 1.45 ± 0.86 (best on 22, top-two on 26), Spline-ℓ1 2.75, MVCS 3.58, Spline-ℓ∞ 4.28, Local Ellipsoid 4.47, Global Ellipsoid 5.15, Empirical Copula 7.13, Absolute-Residual 7.18. Gains over the next-best method in normalised size are modest (e.g. SARCOS 4.0%, QM7b 5.3%, Beijing AQ-6D 7.7%), but they compound in `p` dimensions into large volume reductions (reported as about 25%, 53% and 38%). Read the normalised-size gains as the honest effect size; the volume ratios are the same numbers raised to the power `p`. Appendix E adds univariate results, MVCS variants and Pullback Conformal Sets (neural optimal transport); I did not see their numbers. Ablations (E.1) are listed but were not visible to me.

*What is not claimed.* Coverage is marginal only; conditional and group-conditional coverage are named as future work. There is no dedicated limitations section. Minor: the abstract speaks of two variants, the experiments count three (Spline-ℓ∞, Spline-ℓ1, ICNN).

*A pragmatic 80% alternative (my suggestion, not in the paper).* If the goal is a convex, polytope-shaped region for robust optimisation, use a *gauge* score: pick a polytope `P = {r : a_kᵀ r ≤ b_k, k = 1..m}` containing 0 from the score split (e.g. halfspaces fitted to the outer residual quantiles along a few PCA directions plus the directions your constraints care about), and set `S(r) = max_k a_kᵀ r / b_k`. For a bounded `P` with 0 in its interior this is convex, nonnegative, zero at 0, and *positively homogeneous*, so the calibrated region is exactly `τ̂ · P`: what you designed is what you deploy, its volume is `τ̂^p · vol(P)` in closed form, and the robust counterpart of a linear constraint stays an LP. It needs no network, no volume estimator and no tuning grid; split conformal still gives the guarantee. What you give up is the `x`-dependence (add it by scaling `b_k` with a cheap local-scale model) and the curved boundaries ICNN can learn. The toy example below shows that when the polytope is right, this hits the oracle volume.

**A small example**

Residuals uniform on the triangle with vertices (−1, −1), (2, −1), (−1, 2) (centroid at 0, area 4.5). Every 90% subset of a uniform distribution has area at least 0.9 · 4.5 = 4.05, so that is the oracle. Split sizes 3000 (score) / 3000 (calibration), `α = 0.1`, so `τ̂` is the 2701st smallest calibration score; coverage measured on 200,000 fresh test residuals. Computed with NumPy (`toy.py`, `toy2.py`, scratchpad).

```
score                                     τ̂        area     test coverage
‖r‖_∞ (symmetric box)                     1.331    7.084    0.9012
Mahalanobis (global ellipse)              2.035    5.689    0.8931
asymmetric ℓ1, axis-aligned (no Q)        1.884    8.405    0.9044
asymmetric box (spline-ℓ∞, 1 segment)     0.995    5.469    0.8995   extents [−0.99, 1.34] per axis
triangle gauge max(−r1, −r2, r1 + r2)     0.9514   4.073    0.9049   oracle 4.05, τ̂ ≈ √0.9 = 0.9487
```

What it shows. (1) Coverage sits at ~0.90 for every score: calibration does that job no matter how good or bad the shape is (0.8931 is within about 1.3 standard deviations of 0.9 for `n_cal = 3000`). (2) Only the area moves, by almost a factor of two. (3) Learning asymmetric slopes for a box (the slope ratio 0.74 was "learned" by grid search on the score split) already beats the ellipse. (4) An axis-aligned asymmetric ℓ1 shape is the worst, because its kite is oriented wrongly for this triangle; this is why the spline variant learns a rotation `Q`. (5) A max-of-affine convex score with the right facets (what an ICNN can approximate, and what the gauge heuristic above uses directly) reaches the oracle. The radial Monte Carlo estimate with 4096 directions reproduces the closed-form areas to three decimals (5.469 and 4.073), which is the estimator CoCoNet uses for ICNN regions.

Non-homogeneity in one line: a 1D spline score with slope 1 up to the knot at 1 and slope 3 beyond gives half-widths 0.500, 1.000, 1.167 at levels 0.5, 1.0, 1.5. The set at level 1.5 is not 1.5 times the set at level 1, so the shape trained at `τ_tr = 1` only carries over if `τ̂` lands near 1.

**How it connects**

- [Theoretical Foundations of Conformal Prediction (Angelopoulos et al., 2024)](2024-angelopoulos-conformal-foundations.md): Theorem 9.7 there says that for symmetric methods the score is the only lever; CoCoNet is a systematic way to pull it. Chapter 5's oracle-score view (minimum-volume set = density level set) is the target CoCoNet approximates within the convex class. The training-conditional Beta spread from Theorem 4.1 applies unchanged to `n_cal`.
- [X008 Conformal decision theory](https://github.com/mathematiger/opf_uncertainty_gnn_claude_literature/blob/main/tracks/11-conformal-risk-control/2026-10-15-X008-conformal-decision-theory.md) in the OPF literature repo calibrates against a decision loss; CoCoNet calibrates coverage and optimises volume. For OPF, volume is a proxy: the relevant size is the worst-case cost or constraint violation over the set, which is what Yeh et al. (further reading) train on.
- **Power grids (my inference):** multivariate forecast errors of loads and renewables at several buses are exactly the setting for convex conformal uncertainty sets in robust DC-OPF; the spline-ℓ∞/ℓ1 variants (or the gauge heuristic) keep the robust counterpart an LP. For Grid2Op / PPtopogym topology control, a conformal region over predicted next-step line loadings would let an action be accepted only if the maximum loading over the region stays below 1; for a polytope that is one LP per line, for an ICNN region a small convex program. The catch: `p` equals the number of monitored lines (tens to hundreds), well beyond the paper's `p ≤ 16`, so the Monte Carlo volume loss is the likely bottleneck; the gauge or per-line Bonferroni boxes are the realistic starting point.
- **MuZero / model-based RL (my inference):** the latent dynamics are not observable, so there is nothing to conformalise there; a vector of multi-step reward or value predictions is. Self-play data under a changing policy are not exchangeable, so split conformal as used here would need the online or weighted variants from the foundations book.
- **Calibration taxonomy paper:** a clean example of the "validity by calibration, efficiency by learning" separation: any training objective can be used for the score because the guarantee is attached at the calibration step. That is a useful axis (what the guarantee depends on vs what the optimisation affects) for set-valued uncertainty in the taxonomy.

**Check yourself**

1. The score network is trained with a heuristic, nonconvex objective and a Monte Carlo volume estimate. Why does none of that threaten the coverage guarantee, and which single implementation choice could break it?
2. What do the three corrections `− G(x, 0)`, `− ∇_r G(x, 0)ᵀ r` and `+ ε‖r‖²` each guarantee for the ICNN score, and what would go wrong without each?
3. CoCoNet trains the region at level `τ_tr = 1`, but deploys it at `τ̂`. Why does the coverage term in the loss help efficiency even though calibration fixes coverage anyway, and why would a gauge score not need it?

<details><summary>Answers</summary>

1. Coverage only needs the calibration and test scores to be exchangeable. The score is a fixed function once trained, fitted on `D_score` (and the predictor on `D_pred`), neither of which overlaps `D_cal` or `D_test`; how good or bad the fit is changes the size of the region, not its coverage. What breaks it is letting calibration or test data influence the score or its selection, e.g. choosing hyperparameters by "smallest size that meets coverage" measured on `D_cal`, or reusing calibration points as score-training points.
2. Subtracting `G(x, 0)` makes `S(x, 0) = 0`, so the point prediction is the "most conforming" residual and is always inside the region. Subtracting the linear term makes `S` a Bregman divergence from 0, which is nonnegative by convexity; without it `S` could be negative on one side and the minimum would not sit at 0, so the region might not contain `F(x)` and would be shifted. Adding `ε‖r‖²` makes `S` strictly convex and coercive, so every sublevel set is bounded; without it a `G` that is flat in some direction (e.g. softplus pieces that all saturate) would give an unbounded region with infinite volume.
3. Neither the spline nor the ICNN score is positively homogeneous, so the level-`τ̂` set is not a scaled copy of the level-1 set; its shape differs. The loss optimises the shape only at level 1. Keeping soft training coverage near `1 − α` makes the calibrated `τ̂` land near 1, so the deployed shape is the optimised one. A gauge `max_k a_kᵀ r / b_k` is positively homogeneous: every level set is `τ · P`, so shape and size decouple completely and calibration only rescales.

</details>
