---
title: "PPI++: Efficient Prediction-Powered Inference"
authors: ["Anastasios N. Angelopoulos", "John C. Duchi", "Tijana Zrnic"]
year: 2023
venue: "arXiv preprint arXiv:2311.01453 [stat.ML], v2 Mar 2024"
link: "https://arxiv.org/abs/2311.01453"
added: 2026-12-03
category: "statistics/prediction-powered-inference"
tags: ["prediction-powered-inference", "ppi", "power-tuning", "control-variates", "m-estimation", "wald-interval", "semiparametric-efficiency", "aipw", "glm"]
---

# PPI++ — put a tunable weight on the model's predictions, pick it to minimise the asymptotic variance, and prediction-powered intervals become one convex solve plus a sandwich variance, never worse than using the labels alone

**Main reference:** [PPI++: Efficient Prediction-Powered Inference — A. N. Angelopoulos, J. C. Duchi & T. Zrnic (2023), arXiv:2311.01453](https://arxiv.org/abs/2311.01453) — about 30 pages plus appendix; as far as I could find it is still a preprint (v2, March 2024). Read closely: Section 1 (the two limitations of PPI it fixes: (L1) intractable grid-based sets, (L2) intervals worse than classical when predictions are poor), Section 2 (the λ-weighted rectified loss and its relation to AIPW, eq. 4), Section 4 (Theorem 1: asymptotic normality with the sandwich covariance `Σ_λ`; Algorithm 2), and Section 6 (power tuning: Proposition 2 for `λ*`, the plug-in eq. 8, Example 6.1 for the mean, the one-step estimator). Skim Section 3 (GLMs, Algorithm 1, with linear, logistic, Poisson, multiclass examples; 3.1 exponential families) and Section 5 (the Wald set is asymptotically equivalent to inverting PPI's test at the `1/√n` scale, so nothing is lost by dropping the grid). Section 7: read Figures 1–3 (simulations where prediction noise is dialled up) and Figure 4 (deforestation, where PPI gets worse than classical as `n` grows); the other real-data figures mostly show PPI++ ≈ PPI. The paper reports results in figures only — there is no table of widths or coverage. Code: [github.com/aangelopoulos/ppi_py](https://github.com/aangelopoulos/ppi_py).

**Further reading:**
- [Prediction-Powered Inference — A. N. Angelopoulos, S. Bates, C. Fannjiang, M. I. Jordan & T. Zrnic (2023), Science](https://arxiv.org/abs/2301.09633) — the base method (summarised in this repo): PPI++ with `λ = 1` and a grid-search test inversion.
- [Assumption-lean and data-adaptive post-prediction inference — J. Miao, X. Miao, Y. Wu, J. Zhao & Q. Lu (2025), JMLR 26(179)](https://arxiv.org/abs/2311.14220) — a concurrent competitor (PSPA): also weights the prediction terms to guarantee a gain over classical, with per-coordinate weights rather than one scalar `λ`.
- [Another look at statistical inference with machine learning-imputed data — J. Gronsbell, J. Gao, Z. R. McCaw, Y. Shi & D. Cheng (2024), arXiv:2411.19908](https://arxiv.org/abs/2411.19908) — the counterpoint: ties PPI-type estimators to two-phase sampling and missing-data estimators from decades earlier and proposes a Z-estimator with the same "never worse than classical" goal. Read it to see how much of PPI++ is classical.
- [Cross-prediction-powered inference — T. Zrnic & E. J. Candès (2024), PNAS](https://arxiv.org/abs/2309.16598) — the complement for the case where no pretrained `f` exists; combines naturally with power tuning.

**Why this matters** — PPI showed that a black-box predictor can shrink confidence intervals without ever breaking validity, but it had two practical flaws: its sets come from a grid search that is inexact and infeasible beyond a few dimensions, and with a weak predictor or few unlabeled points its intervals are *wider* than just using the labels. PPI++ is the reference fix and is what the `ppi_py` package is built around. It rewrites PPI as an ordinary M-estimator, so the interval is a standard Wald interval from a sandwich covariance, and it adds one scalar `λ` that interpolates between ignoring the predictions (`λ = 0`) and trusting their debiased version fully (`λ = 1`). The transferable lesson is the control-variate one: when an auxiliary signal is correlated with your target, *estimate how much to lean on it* from the data, and the variance can only go down.

**Core ideas**

*Setup.* As in PPI: labeled `(X_i, Y_i)`, `i = 1..n`; unlabeled `X̃_i`, `i = 1..N`; i.i.d. from one distribution; a fixed predictor `f` independent of both. Target `θ* = argmin_θ L(θ)`, `L(θ) = E[ℓ_θ(X, Y)]`, with `ℓ_θ` convex, `d`-dimensional `θ`. Write `ℓ^f_θ(x) = ℓ_θ(x, f(x))` and `r = lim n/N`.

*The weighted rectified loss.* Empirical losses: `L_n(θ)` with true labels on the labeled set, `L^f_n(θ)` with predictions on the labeled set, `L̃^f_N(θ)` with predictions on the unlabeled set. Then

```
L^PP_λ(θ) = L_n(θ) + λ · ( L̃^f_N(θ) − L^f_n(θ) )
θ̂_λ       = argmin_θ L^PP_λ(θ)
```

The bracket has expectation zero for every `θ` (same function, same distribution, two independent samples), so `L^PP_λ` is unbiased for `L(θ)` for *any* `λ`. `λ = 0` is classical M-estimation on the labels. `λ = 1` is PPI's rectified loss: `L̃^f_N(θ) + (L_n(θ) − L^f_n(θ))`, predictions plus measured loss difference. Read as a control variate: the bracket is a mean-zero quantity correlated with the noise in `L_n`, and `λ` is its coefficient. The AIPW estimator for missing-at-random outcomes with known labeling probability is the member `λ = 1/(1 + r)` (Section 2); the difference is that AIPW would fit `E[Y | X]` as a nuisance, while PPI++ takes `f` as given.

*Asymptotics (Theorem 1).* Under smoothness (differentiability at `θ*` almost everywhere, local Lipschitz losses, positive definite Hessian `H = ∇²L(θ*)`), consistency of `θ̂`, `n/N → r` and `λ̂ → λ`:

```
√n (θ̂_λ̂ − θ*)  ⇒  N(0, Σ_λ)

Σ_λ = H⁻¹ ( r · V_f + V_Δ ) H⁻¹
V_f = λ² · Cov( ∇ℓ^f_{θ*}(X) )                        # noise of the prediction term, from N points
V_Δ = Cov( ∇ℓ_{θ*}(X, Y) − λ ∇ℓ^f_{θ*}(X) )            # noise of the labeled part, from n points
```

The `r · V_f` term is why a small unlabeled set hurts: it scales with `n/N`. Consistency (Proposition 1) holds when `L^PP_λ` is convex and `θ*` unique — true for means for any `λ`, and for GLMs when `λ ∈ [0, 1]`, since outside that range the negative-weighted loss `−λ L^f_n` can break convexity.

*The algorithm (Algorithm 2, general convex M-estimator).*

```
1. choose λ̂ (fixed, or tuned as below)
2. θ̂ = argmin_θ L^PP_λ̂(θ)                                  # one convex solve
3. Ĥ   = (1/n) Σ_{i≤n} ∇²ℓ_θ̂(X_i, Y_i)                       # labeled data
4. V̂_f = λ̂² · Cov_{N+n}( ∇ℓ^f_θ̂ )                           # predictions on all points
5. V̂_Δ = Cov_n( ∇ℓ_θ̂(X_i, Y_i) − λ̂ ∇ℓ^f_θ̂(X_i) )
6. Σ̂   = Ĥ⁻¹ ( (n/N) V̂_f + V̂_Δ ) Ĥ⁻¹
7. CI for coordinate j:  θ̂_j ± z_{1−α/2} · sqrt( Σ̂_jj / n )
   whole vector: ellipsoid with a χ²_d quantile, or Bonferroni box z_{1−α/(2d)}
```

For GLMs (`ℓ_θ = −y θᵀx + ψ(xᵀθ)`, Algorithm 1), the Hessian `ψ''(xᵀθ) x xᵀ` does not involve `y`, so `Ĥ` averages over labeled *and* unlabeled points. This is the fix for (L1): no grid, exact up to the solver, any dimension, and an interval for one coefficient no longer pays the multiplicity correction over all `d` coordinates that PPI's whole-gradient test needed. Section 5 shows the price is nil: PPI's χ²-test inversion and the Wald set agree asymptotically on every `1/√n`-neighbourhood of `θ*`, and PPI's union-bound version was merely conservative.

*Power tuning (Proposition 2).* Choose `λ` to minimise `Tr(Σ_λ)` (a scalar summary; other choices such as the largest diagonal entry give other `λ`):

```
λ* = Tr( H⁻¹ [ Cov(∇ℓ, ∇ℓ^f) + Cov(∇ℓ^f, ∇ℓ) ] H⁻¹ ) / ( 2 (1 + r) · Tr( H⁻¹ Cov(∇ℓ^f) H⁻¹ ) )

Tr(Σ_λ*) = Tr(H⁻¹ Cov(∇ℓ) H⁻¹)  −  [numerator]² / ( 4 (1 + r) Tr(H⁻¹ Cov(∇ℓ^f) H⁻¹) )
         = classical variance − (non-negative term)
```

all evaluated at `θ*`. So the tuned estimator is asymptotically never worse than classical in trace. This is the fix for (L2). The gain is bounded below:

```
Tr(Σ_λ*) ≥ r/(1+r) · Tr(H⁻¹ Cov(∇ℓ) H⁻¹)  +  1/(1+r) · Tr(H⁻¹ E[Cov(∇ℓ | X)] H⁻¹)
```

The right-hand side is, per the paper (citing a companion note), the smallest asymptotic variance any estimator can reach from these two samples. It is attained when the prediction gradient is a non-negative multiple of the conditional expected gradient, `∇ℓ_{θ*}(x, f(x)) = c · E[∇ℓ_{θ*}(x, Y) | X = x]` — roughly, when `f` is an affinely rescaled version of the true regression function. So one scalar `λ` gives full efficiency only for a "good enough" `f`; for a mediocre `f`, a richer correction (per-coordinate weights, or learning `E[Y | X]` as in AIPW/DML) could do better.

*Estimating λ (eq. 8).* Plug-in: cross-covariances `Cov(∇ℓ, ∇ℓ^f)` from the labeled data, `Cov(∇ℓ^f)` from labeled plus unlabeled, `Ĥ` empirical, all evaluated at a preliminary `θ̂` from any fixed `λ ∈ [0, 1]`. Corollary 4: with `λ̂ → λ*`, the final estimator has covariance `Σ_λ*`. The same data are used for `λ̂` and for the final estimate; the paper uses no sample splitting and does not analyse finite-sample effects of this reuse (see the example). If `λ̂` leaves `[0, 1]` (e.g. predictions anti-correlated with outcomes), either clip it, or take one Newton step on `L^PP_λ̂` from a `√n`-consistent start:

```
θ̂_os = θ̂_λ − [ ∇² L^PP_λ̂(θ̂_λ) ]⁻¹ ∇ L^PP_λ̂(θ̂_λ)      (Corollary 5: same limit N(0, Σ_λ*))
```

The authors report clipping and one-step are usually indistinguishable; one-step wins when `f` is anti-correlated, because it can use `λ̂ < 0` (Appendix B, `f(X) = −Y + ε`).

*Mean estimation (Example 6.1).* `ℓ_θ(y) = (y − θ)²` is convex for every `λ`, so no clipping is needed:

```
θ̂_λ = (1/n) Σ Y_i + λ · ( (1/N) Σ f(X̃_i) − (1/n) Σ f(X_i) )
λ*  = Cov(Y, f(X)) / ( (1 + r) · Var(f(X)) )
λ̂   = Cov_n(Y_i, f(X_i)) / ( (1 + n/N) · Var_{N+n}(f) )
n · Var(θ̂_λ*) → Var(Y) − Cov(Y, f)² / ( (1 + r) Var(f) )         # my derivation from Σ_λ with H = 2
```

This is exactly the regression-estimator / control-variate coefficient from survey sampling and Monte Carlo, with the `1 + r` factor accounting for the noise in the unlabeled mean. Two consequences (my derivation): the tuned estimator is invariant to affine changes `f → a f + b`, since `λ*` absorbs `a` and `b` cancels — PPI with `λ = 1` is not; and for a predictor calibrated in the sense `E[Y | f] = f` one has `Cov(Y, f) = Var(f)`, so `λ* = 1/(1 + r)`, the AIPW weight.

*Experiments (Section 7).* All at `α = 0.1`, comparing classical (`λ = 0`), PPI (`λ = 1`) and PPI++ (`λ̂`), with average width and coverage over 100 trials or 100 random splits.
- *Simulations* (`N = 10,000`): mean with `f = Y + σ ε`, `σ ∈ {0.1, 1, 2}`, `n` 200–1,000 (Fig. 1); linear regression `d = 2`, `σ ∈ {0.1, 0.5, 1}`, `n` 1,000–5,000 (Fig. 2); logistic `d = 2` with labels flipped with probability `σ ∈ {0.01, 0.1, 0.2}`, `n` 200–1,000 (Fig. 3). PPI++ tracks the better of classical and PPI and beats both at intermediate noise.
- *Deforestation* (Fig. 4): only 1,596 parcels, `N = 1,596 − n`; as `n` grows `N` shrinks, PPI becomes worse than classical, PPI++ stays best. This is the cleanest demonstration of (L2).
- *Galaxies* (Fig. 5), *AlphaFold odds ratio with a delta-method interval* (Fig. 6), *census linear and logistic regression* (Figs. 7–8): with strong predictors and large `N`, PPI++ ≈ PPI, both well below classical.
- *Grid comparison* (Fig. 9): original PPI on logistic regression with grids of 100–5,000 points and `d` 1–5 is slower, wider, and sometimes returns unbounded sets.
Coverage in the figures is near nominal throughout; the gains are read off plots, with no numeric effective-sample-size figures.

*Caveats.*
- All guarantees are asymptotic: normality, coverage, optimality of `λ*` and "never worse than classical" hold in the limit. PPI had finite-sample variants (concentration-based sets); PPI++ does not.
- `λ̂` is fitted on the same labeled data whose mean it then corrects. This leaves an `O(1/n)` bias (my simulation below), negligible asymptotically but visible at `n ≈ 50`. Cross-fitting `λ` removes it. The paper does not discuss this.
- A single scalar `λ` for a `d`-dimensional parameter is a compromise: optimising the trace can help some coordinates and hurt others. Per-coordinate weights (as in PSPA) or coordinate-specific `λ` are natural refinements; the paper notes that other scalarisations exist.
- Convexity of `L^PP_λ` holds for GLMs only for `λ ∈ [0, 1]`; with clipping the optimality claim applies to the clipped `λ`.
- The data assumptions of PPI remain: random labeled subset, same distribution, `f` independent of the data.

**A small example**

Same hypothetical setting as the PPI entry, simulated with NumPy (`python3 -I`, 4,000 replications, 95% intervals): `Y = 1` if a snapshot overloads a line under full AC simulation, `p = 0.2`; `f` is a cheap binary surrogate; `n = 200` labels. Each row gives theory half-widths from `Var(Y) = 0.16` and the moments of `f`, and the simulated coverage.

| scenario | `λ*` (mean `λ̂`) | classical | PPI (`λ = 1`) | PPI++ (`λ̂`) | PPI / PPI++ coverage |
|---|---|---|---|---|---|
| A: good surrogate (85% recall, 2% false alarms), `N = 20,000` | 0.868 (0.869) | 0.0554 | 0.0301 | 0.0293 | 94.4% / 93.1% |
| B: poor surrogate (55% recall, 25% false alarms), `N = 20,000` | 0.222 (0.222) | 0.0554 | 0.0733 | 0.0536 | 95.0% / 94.7% |
| C: good surrogate, only `N = 300` | 0.526 (0.526) | 0.0554 | 0.0531 | 0.0416 | 95.1% / 93.4% |

In B, PPI's interval is 32% *wider* than classical, because `Var(f − Y) = 0.278 > Var(Y) = 0.16`; PPI++ shrinks the weight to 0.22 and ends slightly below classical (variance ratio 1.07). In C, the `r · V_f` term with `r = 2/3` makes full trust costly; `λ* ≈ 0.53` turns PPI's ratio of 1.09 into 1.78. In A, the two nearly coincide.

*Recalibration check (scenario A, exact moments).* Replace `f` by its calibrated version `E[Y | f]` (0.914 when `f = 1`, 0.037 when `f = 0`). PPI's half-width drops from 0.0301 to 0.0293, PPI++ stays at 0.0293, and `λ*` becomes 0.990 = `1/(1 + r)` with `r = 0.01`, as derived above. Power tuning does the recalibration implicitly.

*Reusing the labels for `λ̂` (scenario A, 20,000 replications, seed 1).*

| `n` | bias, same-data `λ̂` | bias, 2-fold cross-fitted `λ̂` | coverage same-data / cross-fit | PPI coverage | classical coverage |
|---|---|---|---|---|---|
| 50 | −0.0110 | −0.0003 | 83.2% / 85.0% | 87.8% | 93.5% |
| 100 | −0.0053 | −0.0002 | 91.0% / 90.8% | 93.3% | 93.3% |
| 200 | −0.0028 | +0.0000 | 92.9% / 93.2% | 94.5% | 94.2% |

The bias halves as `n` doubles, i.e. it is `O(1/n)`, about a third of the standard error at `n = 50` and a fifth at `n = 200`. Cross-fitting `λ` (fit it on one half of the labels, apply it to the other, swap) removes it. Coverage at `n = 50` is low for every prediction-powered method, mostly because the rectifier of a rare binary outcome is far from normal; the same-data `λ̂` costs another few points. With few labels, cross-fit `λ̂`, or fall back to PPI's finite-sample sets.

**How it connects**

- [Prediction-Powered Inference (Angelopoulos et al., 2023)](2023-angelopoulos-prediction-powered-inference.md): the `λ = 1` special case with grid inversion. PPI++ keeps its validity logic and replaces its computation and its fixed trust in `f`.
- [Double/Debiased Machine Learning (Chernozhukov et al., 2018)](../causal-inference/2018-chernozhukov-double-ml.md): PPI++ sits between plug-in and DML. Like DML, it uses a debiased estimating equation, here with the labeling probability known by design; unlike DML, it does not learn the nuisance `E[Y | X]` but gets it from `f` and only tunes one scalar. Cross-fitting, central in DML, is absent here and would fix the `O(1/n)` bias above.
- [Beyond Calibration: grouping loss (Perez-Lebel et al., 2023)](../../machine-learning/calibration/2023-perez-lebel-grouping-loss.md) and the **calibration taxonomy paper** (my inference): PPI++ is an inference procedure whose efficiency is invariant to affine recalibration of `f`, and for a calibrated `f` the optimal weight is exactly the AIPW weight `1/(1 + r)`. What drives the gain is `Corr(Y, f)²` — discrimination/refinement, not calibration. A clean, citable example that calibration and usefulness for downstream estimation are different axes.
- **Power grids, surrogate-assisted evaluation (my inference):** for "violation rate" or "expected overload" estimates over large scenario sets with a GNN or DC proxy plus a random AC-checked subset, use PPI++ rather than PPI. A DC proxy's error grows with loading, and in stressed regimes it may be barely informative (scenario B); tuning protects against that without a separate decision. For vector targets (e.g. per-line overload rates), the trace-optimal scalar `λ` may be poor for some lines — use per-line `λ` and a Bonferroni or ellipsoid set. Related OPF entries: [Optimization Learning proxies](https://github.com/mathematiger/opf_uncertainty_gnn_claude_literature/blob/main/tracks/06-learning-to-optimize/2026-10-22-X012-optimization-learning-primal-dual-proxies.md), [DC power flow](https://github.com/mathematiger/opf_uncertainty_gnn_claude_literature/blob/main/tracks/01-grid-physics/2026-10-16-A06-dc-power-flow-ptdfs.md).
- **MuZero evaluation (my inference):** to estimate a topology agent's survival rate or reward over many Grid2Op/PPtopogym chronics, let `f` be the outcome predicted by the learned model (or the agent's value head) on every chronic and `Y` the real rollout on a random subset. The mean-case formula then gives a valid interval, and `λ̂` tells you how much the learned model is worth for evaluation: `λ̂ ≈ 0` is a quantitative sign that the model's predictions carry little information about real outcomes. If chronics are grouped (same month, same grid state), the i.i.d. assumption needs a cluster-level variance.
- **RL theory:** `λ*` is the optimal control-variate coefficient; the same algebra underlies baseline selection in policy-gradient variance reduction and doubly robust off-policy evaluation.

**Check yourself**

1. For the mean, derive `λ*` from `n · Var(θ̂_λ) ≈ Var(Y − λ f) + r λ² Var(f)` and show that the minimum is never above `Var(Y)`. What happens to `λ*` and to the gain when `N → ∞` and the predictor is perfect?
2. Why does PPI++ give a valid interval for a single logistic-regression coefficient without the Bonferroni correction that PPI's Algorithm 3 needs?
3. In scenario B, PPI is valid but wider than classical. Why is "run both and report the narrower interval" not an acceptable fix, while choosing `λ̂` from the same data is (asymptotically)?

<details><summary>Answers</summary>

1. The derivative in `λ` is `−2 Cov(Y, f) + 2λ Var(f) + 2 r λ Var(f)`, which vanishes at `λ* = Cov(Y, f) / ((1 + r) Var(f))`. Plugging in gives `Var(Y) − Cov(Y, f)² / ((1 + r) Var(f)) ≤ Var(Y)`, with equality only when `Cov(Y, f) = 0`. With `N → ∞` (`r → 0`) and `f = Y`: `λ* = 1` and the variance tends to `Var(Y) − Var(Y) = 0`, i.e. the labeled data are only needed to confirm the absence of bias. With finite `N` and perfect `f`, `λ* = 1/(1 + r)` and the variance becomes `Var(Y) · r/(1 + r)`, i.e. roughly the classical variance with `n + N` points.
2. PPI tests whether the whole gradient vector is zero at each grid point, so a set valid for `θ*` as a vector needs a union bound over the `d` coordinate tests, and the interval for one coordinate is the projection of that set. PPI++ estimates `θ̂` by one convex solve and has a joint asymptotic normal distribution with covariance `Σ_λ/n`. The marginal of any single coordinate is normal with variance `Σ_jj/n`, so a one-coordinate interval uses `z_{1−α/2}`; the other coordinates are handled as nuisances by the M-estimation, not by a test.
3. Picking the narrower interval after seeing both is a data-dependent choice between two intervals each with coverage `1 − α`. The minimum of two valid intervals does not have coverage `1 − α`: it fails whenever either fails on the "favourable" side. Choosing `λ̂` is a continuous, consistent estimate of a fixed population quantity `λ*`. By Slutsky the limiting distribution is the same as if `λ*` were known, so the plug-in Wald interval keeps asymptotic coverage. The finite-sample price is the small `O(1/n)` bias from reusing the data, which cross-fitting removes.

</details>
