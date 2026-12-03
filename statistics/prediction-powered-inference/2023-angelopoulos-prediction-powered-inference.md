---
title: "Prediction-Powered Inference"
authors: ["Anastasios N. Angelopoulos", "Stephen Bates", "Clara Fannjiang", "Michael I. Jordan", "Tijana Zrnic"]
year: 2023
venue: "Science 382(6671), 669–674 (2023); extended version arXiv:2301.09633 [stat.ML], v4 Nov 2023"
link: "https://arxiv.org/abs/2301.09633"
added: 2026-12-03
category: "statistics/prediction-powered-inference"
tags: ["prediction-powered-inference", "ppi", "semi-supervised-inference", "rectifier", "confidence-intervals", "control-variates", "difference-estimator", "m-estimation", "distribution-shift"]
---

# PPI — use a black-box model's predictions on lots of unlabeled data, measure the model's average error on a few labeled points, subtract it, and you get valid confidence intervals that shrink as the model gets better

**Main reference:** [Prediction-Powered Inference — A. N. Angelopoulos, S. Bates, C. Fannjiang, M. I. Jordan & T. Zrnic (2023), Science 382(6671), 669–674](https://arxiv.org/abs/2301.09633) (journal DOI [10.1126/science.adi6000](https://doi.org/10.1126/science.adi6000)). The Science article is short; read the arXiv v4 version, which has all algorithms, proofs and appendices (about 60 pages, most of it appendix). Read closely: Section 1.1 (the general principle: rectifier plus imputed quantity), Section 1.3 (mean estimation, eqs. 1–2 — the whole idea in two lines), Section 2 up to Theorem 1 (convex estimands, the rectifier on the *gradient*, the Minkowski-sum confidence set), and Section 2.1 (Algorithms 1–5: mean, quantile, logistic regression, linear regression, general convex loss). Skim Section 3 (seven applications: AlphaFold/proteomics, galaxy morphology, yeast gene expression, Amazon deforestation, census income and health insurance, covariate-shifted census, plankton counting) for the "labels needed to reject the null" numbers, and Section 4 (non-convex losses via data splitting, covariate shift with known density ratio, label shift, the point estimate). Read Appendix G slowly: it is the honest part, showing when PPI loses to classical inference. Table 1 lists gradient and rectifier per estimand; in the text I read, some of its signs disagree with the algorithm boxes, so trust the boxes. Code: the `ppi_py` package, [github.com/aangelopoulos/ppi_py](https://github.com/aangelopoulos/ppi_py).

**Further reading:**
- [Methods for correcting inference based on outcomes predicted by machine learning — S. Wang, T. H. McCormick & J. T. Leek (2020), PNAS 117(48)](https://doi.org/10.1073/pnas.2001238117) — the predecessor ("postpi"): it models the relation between predicted and observed outcomes on a test set and corrects downstream regression. The PPI authors call it the closest prior work; it needs a correctly specified relation model, which PPI avoids.
- [Revisiting inference after prediction — K. Motwani & D. Witten (2023), JMLR 24(394)](https://arxiv.org/abs/2306.13746) — independent check of both approaches: PPI controls type-I error whatever the model quality, postpi only under strong conditions such as a near-perfect predictor. Read it as the outside confirmation of PPI's validity claim.
- [PPI++: Efficient Prediction-Powered Inference — A. N. Angelopoulos, J. C. Duchi & T. Zrnic (2023), arXiv:2311.01453](https://arxiv.org/abs/2311.01453) — the direct follow-up (summarised in this repo, see below): replaces grid search by a Wald interval and tunes the weight on the predictions so the interval is never worse than classical.
- [Cross-prediction-powered inference — T. Zrnic & E. J. Candès (2024), PNAS](https://arxiv.org/abs/2309.16598) — for the case without a pretrained model: train the predictor by cross-fitting on the labeled data instead of splitting off a training set, which PPI would need.

**Why this matters** — Scientists increasingly have a strong predictor (AlphaFold, a vision model, a surrogate simulator) that can label millions of units cheaply, plus a few hundred expensive gold-standard measurements. Treating predictions as data gives narrow intervals around the wrong value; ignoring them throws away information. PPI is the reference that turns this into a clean recipe with no assumptions on the predictor: estimate the target with predictions, estimate the predictor's systematic error (the *rectifier*) on the labeled data, and combine the two uncertainties. The transferable lesson is that you never need to trust a model to use it for inference — you only need an independent sample on which to measure its bias for the specific quantity you care about, and the model's quality then shows up only in the width of the interval, never in its validity.

**Core ideas**

*Setup.* Labeled data `(X_i, Y_i)`, `i = 1..n`; unlabeled features `X̃_i`, `i = 1..N`, usually `N ≫ n`; both i.i.d. from the same `P`. A predictor `f: 𝒳 → 𝒴` is fixed in advance — trained on other data, so independent of both samples. Nothing is assumed about its accuracy. The target is a population M-estimand

```
θ* = argmin_θ  E[ ℓ_θ(X, Y) ],     ℓ_θ convex in θ
```

which covers means (`ℓ = (y − θ)²`), quantiles (pinball loss), linear and logistic regression coefficients.

*Mean estimation: the whole idea.* With `θ̃^f = (1/N) Σ f(X̃_i)` the imputed mean and `Δ̂ = (1/n) Σ (f(X_i) − Y_i)` the measured average error,

```
θ̂^PP = θ̃^f − Δ̂ = (1/N) Σ_i f(X̃_i) − (1/n) Σ_i (f(X_i) − Y_i)                    (1)

C^PP = θ̂^PP ± z_{1−α/2} · sqrt( σ̂²_{f−Y} / n + σ̂²_f / N )                        (2)
```

`σ̂²_{f−Y}` is the sample variance of the residuals `f(X_i) − Y_i` on the labeled set, `σ̂²_f` the sample variance of `f(X̃_i)` on the unlabeled set. Both terms are unbiased for their population counterparts and independent, so `θ̂^PP` is unbiased for `E[Y]` whatever `f` is. The classical interval has half-width `z · sqrt(σ²_Y / n)`. With `N ≫ n` the second term vanishes and PPI wins exactly when `Var(f(X) − Y) < Var(Y)` — the model's residuals are less variable than the outcome itself. This is the survey-sampling *difference estimator* with a black-box auxiliary variable; the paper says so and positions PPI as an extension of model-assisted survey sampling.

*Why not correct the parameter directly.* For a regression coefficient, the bias of the "impute then fit" estimator is a complicated nonlinear function of the model error. PPI instead rectifies the *optimality condition*. Under a mild nondegeneracy condition (eq. 4 — automatic for differentiable losses), `θ*` is characterised by a zero expected (sub)gradient `E[g_{θ*}(X, Y)] = 0`. For any fixed `θ`, split that expectation into a predicted part and a correction:

```
E[g_θ(X, Y)] = E[g_θ(X, f(X))]  +  Δ_θ,
Δ_θ := E[ g_θ(X, Y) − g_θ(X, f(X)) ]                                             (5)  rectifier
```

Each term is a plain mean for fixed `θ`: the first estimated on the `N` unlabeled points, the rectifier on the `n` labeled points. Then test every `θ` for "expected gradient = 0" and keep those not rejected:

```
Theorem 1.  Let R_δ(θ) satisfy P(Δ_θ ∈ R_δ(θ)) ≥ 1 − δ and
            T_{α−δ}(θ) satisfy P(E[g_θ(X, f(X))] ∈ T_{α−δ}(θ)) ≥ 1 − (α − δ). Then

            C^PP_α = { θ : 0 ∈ R_δ(θ) + T_{α−δ}(θ) }       (Minkowski sum)

            satisfies P(θ* ∈ C^PP_α) ≥ 1 − α,   for any δ ∈ (0, α).
```

The proof is a union bound evaluated only at `θ = θ*`: if both sets cover at `θ*`, their sum contains `E[g_{θ*}(X, Y)] = 0`. Validity therefore needs only valid mean confidence sets at the single point `θ*` — no uniformity over `θ`, no model assumptions. With CLT-based sets the result is asymptotic (Theorem C.1 in the appendix, with `n/N` converging); with concentration-inequality sets (Appendix C.2, e.g. Hoeffding/betting bounds) it is finite-sample.

*The concrete algorithms (Section 2.1).* All follow the same template: for each `θ` on a grid, compute the imputed gradient mean `ĝ^f_θ` on `X̃`, the rectifier `Δ̂_θ` on `(X, Y)`, their standard errors, and keep `θ` if `|ĝ^f_θ + Δ̂_θ| ≤ z · sqrt(σ̂²_Δ(θ)/n + σ̂²_g(θ)/N)` (with the paper's sign convention `Δ = g(Y) − g(f)`).

```
Quantile q (Alg. 2):   Δ̂_θ  = (1/n) Σ ( 1{Y_i ≤ θ} − 1{f(X_i) ≤ θ} )
                       F̂(θ) = (1/N) Σ 1{f(X̃_i) ≤ θ}
                       keep θ if | F̂(θ) + Δ̂_θ − q | ≤ z_{1−α/2} sqrt( σ̂²_Δ(θ)/n + σ̂²_g(θ)/N )

Logistic (Alg. 3):     μ_θ(x) = 1/(1 + exp(−xᵀθ))
                       Δ̂_j    = (1/n) Σ X_ij ( f(X_i) − Y_i )          # does not depend on θ
                       ĝ_θ,j  = (1/N) Σ X̃_ij ( μ_θ(X̃_i) − f(X̃_i) )
                       keep θ if |ĝ_θ,j + Δ̂_j| ≤ z_{1−α/(2d)} sqrt(σ̂²_Δ,j/n + σ̂²_g,j(θ)/N)  for all j

Linear (Alg. 4):       θ̂^PP = X̃⁺ f(X̃) − X⁺ ( f(X) − Y )           # no grid: closed form
                       sandwich variances V = Σ⁻¹ M Σ⁻¹ on each sample, interval for coordinate j*
```

Two design choices matter. First, for logistic regression the rectifier is free of `θ` because the gradient is linear in `y`, so only the imputed term needs re-evaluating on the grid. Second, the logistic box uses a Bonferroni level `α/d` across coordinates: the test asks the *whole* gradient vector to be near zero, so even an interval for one coefficient pays a multiplicity price. In the text I read, the general Algorithm 5 displays `z_{1−α/2}` while its proof (Theorem C.1) uses `z_{1−α/(2p)}` with a union bound over `p` coordinates; use the corrected level. The grid search is the method's practical weakness: it is inexact, its cost explodes beyond two or three dimensions, and the Bonferroni step makes it conservative. PPI++ removes both.

*Results (Section 3).* Every application compares three intervals over repeated random labeled/unlabeled splits: classical (labeled data only), imputation (predictions treated as truth), and PPI. Imputation is narrow and misses the truth in every case where it is reported. PPI covers and is narrower than classical. The paper summarises the gain as the number of labels needed to reject a scientific null hypothesis (I did not check how these are aggregated across splits):

| application | estimand | predictor | PPI `n` | classical `n` |
|---|---|---|---|---|
| proteomics | odds ratio, disorder vs. phosphorylation | AlphaFold | 316 | 799 |
| galaxy morphology | fraction with spiral arms | vision model, Galaxy Zoo 2 | 189 | 449 |
| gene expression | median expression of yeast promoters | transformer | 764 | 900 |
| deforestation | fraction of Amazon deforested | satellite forest-cover model | 21 | 35 |
| census | logistic coefficient, income → private insurance | gradient-boosted trees, prior year | 5,569 | 6,653 |
| census, covariate shift | OLS coefficient, age/sex → income | gradient-boosted trees | 177 | 282 |

Plankton counting under label shift (2013 labeled, 2014 unlabeled) shows coverage only; no classical comparison is given. The gains range from 1.2× to 2.5× fewer labels. Note that they depend on `N` being huge in most cases; the deforestation study has only 1,596 parcels in total, so there `N = 1,596 − n` is small.

*Extensions (Section 4).* Non-convex risk minimisation (mode, Tukey biweight, best-subset selection) rectifies the *loss* `ℓ_θ(X, Y) − ℓ_θ(X, f(X))` instead of the gradient and needs a data split of the unlabeled set (Theorem 2). Covariate shift with a *known* density ratio `w(x) = dQ_X/dP_X` reweights the gradient, `g^w_θ = w(x) g_θ` (Corollary 1). Label shift uses a confusion matrix estimated on labeled data plus a DKW bound on the unlabeled predictions (Theorem 3); it gets more conservative as the number of classes grows. The point estimate `θ̂^PP` minimises the rectified loss and always lies in the interval.

*When PPI loses (Appendix G).* For the mean, PPI's variance is `Var(f)/N + Var(f − Y)/n` against classical `Var(Y)/n`. With `N ≈ n` the first term is not negligible and PPI should not help. For a binary outcome with a symmetric flip rate `η`, `Var(f − Y) = η − η²(1 − 2p)²` against `Var(Y) = p(1 − p)`: at `p = 0.5` the model must err less than 25% of the time; at `p = 0.1` less than about 9.6% — rare outcomes demand much better models. Two reruns confirm this: deforestation with a linear model in place of boosting needs 40 labels instead of the classical 35; AlphaFold with only `N = 1000` unlabeled points needs 869 instead of 652.

*Caveats.*
- PPI is *never invalid* but *can be worse than classical*. The user cannot know which case applies in advance without looking at the labeled data, and choosing between PPI and classical after looking breaks the guarantee. This is exactly the gap PPI++ closes.
- `f` must be independent of the labeled data. If you fine-tune on part of your labeled set, that part is lost for the rectifier (the deforestation study does this). Cross-prediction addresses it.
- The labeled sample must be a random sample from the same population as the unlabeled one (or from a known shift). If labels are collected where the model looks wrong, or where it is cheap to measure, the rectifier is biased. The covariate-shift extension needs the density ratio *known*, not estimated.
- The CLT intervals rest on the rectifier being approximately normal. With a rare outcome and a good model, `f − Y` is mostly zero with a few ±1s, and with small `n` coverage degrades (see the example). The finite-sample versions in Appendix C.2 avoid this at the cost of width.
- The grid algorithms are inexact: coverage holds for `θ*`, but a coarse grid can miss or blur the set's boundary.

**A small example**

All numbers below come from a short NumPy simulation (`python3 -I`, seed 0, 4,000 replications, 95% intervals). A hypothetical grid setting: `Y = 1` if a snapshot overloads a line under a full AC simulation (expensive), `p = P(Y = 1) = 0.2`; `f` is a cheap surrogate (say a DC flow or a GNN) that misses 15% of overloads and raises false alarms on 2% of safe snapshots. So `E[f] = 0.186` — the surrogate underestimates the rate by 1.4 points. Labeled `n = 200`, unlabeled `N = 20,000`.

Population moments: `Var(Y) = 0.160`, `Var(f) = 0.151`, `Var(f − Y) = 0.046`.

| method | mean estimate | avg. half-width | coverage |
|---|---|---|---|
| classical | 0.2004 | 0.0554 | 94.2% |
| imputation | 0.1861 | 0.0054 | 0.1% |
| PPI (eqs. 1–2) | 0.2003 | 0.0298 | 94.4% |

Imputation is ten times narrower than classical and centred on the surrogate's biased rate, so it almost never covers. PPI is unbiased and its variance ratio to classical is `0.160 / (0.046 + 0.151 · 200/20,000) = 3.38`: 200 labels plus the surrogate are worth about 676 labels alone.

Two stress tests with the same surrogate:
- *Few unlabeled points* (`N = 300`): the `Var(f)/N` term is no longer small, the variance ratio drops to 1.09, and PPI's half-width is 0.0530 against classical 0.0554 — almost no gain, matching Appendix G.
- *Few labels* (`n = 50`, `N = 20,000`, 20,000 replications, seed 1): PPI's coverage drops to 87.8% (classical: 93.5%). With 50 labels the rectifier has only about two non-zero residuals per sample on average, so the normal approximation is poor. The validity guarantee is asymptotic here.

Appendix G's binary threshold also checks out numerically: solving `η − η²(1 − 2p)² = p(1 − p)` gives `η = 0.2500` at `p = 0.5` and `η = 0.0959` at `p = 0.1`.

**How it connects**

- [PPI++ (Angelopoulos, Duchi & Zrnic, 2023)](2023-angelopoulos-ppi-plus-plus.md): the same estimand, a Wald interval instead of the grid, and a tuned weight `λ` on the predictions. Read PPI for the idea, PPI++ for what to use.
- [Double/Debiased Machine Learning (Chernozhukov et al., 2018)](../causal-inference/2018-chernozhukov-double-ml.md): the rectifier is the "debiasing term" of an AIPW-type score with the missingness probability fixed by design (a unit is labeled or not at random). DML learns the nuisance and needs cross-fitting and rate conditions; PPI gets the nuisance for free from an externally trained `f` and so needs neither — the price is that `f` cannot be tuned to the data at hand.
- [Theoretical Foundations of Conformal Prediction (Angelopoulos et al., 2024)](../conformal-prediction/2024-angelopoulos-conformal-foundations.md): same authors, same stance (black-box model, guarantee from a held-out calibration sample), different target. Conformal covers a *future label*; PPI covers a *population parameter*. In both, the held-out sample measures how wrong the model is, and its size controls the price paid.
- [Beyond Calibration: grouping loss (Perez-Lebel et al., 2023)](../../machine-learning/calibration/2023-perez-lebel-grouping-loss.md) and the **calibration taxonomy paper** (my inference): for the mean, the PPI rectifier is minus the calibration error *in the large*, `E[f − Y]`, and the width is driven by `Var(f − Y)`, which is a squared-error score, not a calibration quantity. A perfectly calibrated but uninformative predictor (`f ≡ E[Y]`) gives no gain. So PPI is a clean example where calibration buys nothing and refinement/sharpness is what matters — a useful case for the taxonomy's "what is calibration *for*" axis.
- **Power grids, surrogate evaluation (my inference):** estimating "fraction of N-1 contingencies or snapshots with a violation" or "average line loading after an action" over a large scenario set is exactly PPI's setting: a GNN or DC proxy labels every scenario, and a random subset gets full AC power flow. See the OPF-proxy entry [Optimization Learning (Van Hentenryck, 2025)](https://github.com/mathematiger/opf_uncertainty_gnn_claude_literature/blob/main/tracks/06-learning-to-optimize/2026-10-22-X012-optimization-learning-primal-dual-proxies.md) and [DC power flow and where it breaks](https://github.com/mathematiger/opf_uncertainty_gnn_claude_literature/blob/main/tracks/01-grid-physics/2026-10-16-A06-dc-power-flow-ptdfs.md): PPI turns "the proxy is usually close" into a valid interval for the AC quantity, with the AC budget set by the proxy's residual variance.
- **MuZero / Grid2Op evaluation (my inference):** to report a topology policy's survival rate or cost over many chronics, run cheap rollouts in the learned model (or a DC simulator) on all chronics and full Grid2Op/PPtopogym rollouts on a random subset. The rectifier measures the learned model's bias for *that statistic*, and the learned dynamics never need to be trusted. Caveat: the "cheap" predictions must not use the evaluation chronics for training.
- [Conformal: jackknife+ and CV+](https://github.com/mathematiger/opf_uncertainty_gnn_claude_literature/blob/main/tracks/11-conformal-risk-control/2026-10-31-X017-jackknife-plus-cv-plus.md): the conformal analogue of the "do I have to spend labeled data on training?" question, which cross-prediction answers for PPI.

**Check yourself**

1. Why is the imputation interval in the example invalid even though the surrogate is quite accurate (85% recall, 2% false alarms), and why does PPI stay valid even for a terrible surrogate?
2. For logistic regression, why does PPI rectify the expected gradient at each candidate `θ` instead of estimating the bias `θ̂^imputed − θ*` and subtracting it?
3. You have `n = 500` labels and an excellent predictor, but only `N = 500` unlabeled points. Using the mean case, explain why PPI cannot help much and what the best achievable variance ratio to classical is as the predictor becomes perfect.

<details><summary>Answers</summary>

1. Imputation estimates `E[f(X)] = 0.186`, not `E[Y] = 0.2`. Its interval reflects only the sampling noise of `f` over 20,000 points (half-width 0.005), so a 1.4-point systematic bias is many half-widths away from the truth, and more unlabeled data makes it worse — the interval shrinks around the wrong value. PPI adds the labeled-sample estimate of `E[Y − f(X)]`, which is unbiased for that bias whatever `f` is, because the labeled points are a random sample and `f` is fixed. A terrible `f` only inflates `Var(f − Y)` and hence the width.
2. The bias of a fitted coefficient is a nonlinear functional of the joint law of `(X, Y, f(X))`, with no simple unbiased estimator. The first-order condition, by contrast, is an *expectation* for each fixed `θ`: `E[g_θ(X, Y)] = E[g_θ(X, f(X))] + Δ_θ`, and both terms are plain means with standard confidence intervals. Testing "is the expected gradient zero at `θ`?" and inverting the test turns parameter inference into a family of mean-estimation problems, and validity needs only the one at `θ*`. The cost is the grid search.
3. PPI's variance is `Var(f)/N + Var(f − Y)/n`. With a perfect predictor `Var(f − Y) → 0` and `Var(f) → Var(Y)`, so the variance tends to `Var(Y)/N`; the ratio to classical `Var(Y)/n` is `N/n = 1` here: no gain at all. In general a perfect model can at most turn the problem into classical inference with `N` instead of `n` points. With `N = n` and an imperfect model, write `Var(Y) = Var(f) + Var(f − Y) − 2 Cov(f, f − Y)`: PPI beats classical only if `Cov(f, f − Y) < 0`. The ideal regression function `f = E[Y | X]` has `Cov(f, f − Y) = 0` and merely ties; an overconfident model (`Cov > 0`) loses. (PPI++ fixes this by down-weighting the predictions.)

</details>
