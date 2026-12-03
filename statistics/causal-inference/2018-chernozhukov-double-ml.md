---
title: "Double/Debiased Machine Learning for Treatment and Structural Parameters"
authors: ["Victor Chernozhukov", "Denis Chetverikov", "Mert Demirer", "Esther Duflo", "Christian Hansen", "Whitney Newey", "James Robins"]
year: 2018
venue: "The Econometrics Journal 21(1), C1–C68 (2018); arXiv:1608.00060 [stat.ML], v7 Nov 2024"
link: "https://arxiv.org/abs/1608.00060"
added: 2026-12-03
category: "statistics/causal-inference"
tags: ["double-machine-learning", "causal-inference", "semiparametric", "neyman-orthogonality", "cross-fitting", "sample-splitting", "treatment-effects", "doubly-robust", "aipw"]
---

# Double ML — make the estimating equation insensitive to nuisance errors, then cross-fit, and any decent ML learner gives √N-valid confidence intervals for a low-dimensional target

**Main reference:** [Double/Debiased Machine Learning for Treatment and Structural Parameters — V. Chernozhukov, D. Chetverikov, M. Demirer, E. Duflo, C. Hansen, W. Newey & J. Robins (2018), The Econometrics Journal 21(1), C1–C68](https://arxiv.org/abs/1608.00060) (journal DOI [10.1111/ectj.12097](https://doi.org/10.1111/ectj.12097)) — about 70 pages. Read closely: Section 1 (the partially linear example, the bias decomposition of the naive estimator in eqs. 1.3–1.5, and Figures 1 and 2, which separate the two failure modes); Section 2.1 (Definitions 2.1 and 2.2: Neyman orthogonality and near-orthogonality); Section 3.1 (DML1 and DML2, Definitions 3.1 and 3.2) with Theorem 3.1 for linear scores and the variance estimator; Section 3.4 (aggregating over repeated splits by the median); Section 4.1 (the two partially linear scores 4.3 and 4.4 and Assumption 4.1); Section 5.1 (ATE and ATTE scores 5.3 and 5.4). Skim: Section 2.2 (five recipes for building orthogonal scores — read 2.2.1 Neyman's construction and 2.2.3 concentrating-out, skim the rest), Section 3.3 (nonlinear scores, GMM-style theory), Section 4.2 (partially linear IV), Section 5.2 (LATE), and the proofs. In the empirical Tables 1–4, read the two standard errors carefully: brackets are the median split-level SE, parentheses additionally account for variation across the 100 random splits. The v7 arXiv version carries a footnote correcting Assumptions 4.1 and 4.2 (credited to Rui Wang); I did not check what exactly changed, so cite the version you use. The paper ships no code; the [DoubleML](https://docs.doubleml.org) packages for Python and R ([Bach et al., 2022, JMLR, arXiv:2104.03220](https://arxiv.org/abs/2104.03220)) implement it.

**Further reading:**
- [Root-N-Consistent Semiparametric Regression — P. M. Robinson (1988), Econometrica 56(4)](https://doi.org/10.2307/1912705) — the classical ancestor: residualise `Y` and `D` on `X` nonparametrically, then regress residual on residual. DML's score 4.4 is exactly this, with ML learners and cross-fitting in place of kernels and Donsker conditions.
- [Inference on Treatment Effects After Selection Amongst High-Dimensional Controls — A. Belloni, V. Chernozhukov & C. Hansen (2014), Review of Economic Studies](https://arxiv.org/abs/1201.0224) — the Lasso-specific predecessor ("double selection"); DML generalises its orthogonality argument to any learner and drops sparsity in favour of rate conditions.
- [Automatic Debiased Machine Learning of Causal and Structural Effects — V. Chernozhukov, W. K. Newey & R. Singh (2022), Econometrica](https://arxiv.org/abs/1809.05224) — follow-up that learns the bias-correction term (the Riesz representer) directly, so one no longer has to derive the orthogonal score by hand for each functional.
- [Double Reinforcement Learning for Efficient Off-Policy Evaluation in Markov Decision Processes — N. Kallus & M. Uehara (2020), JMLR](https://arxiv.org/abs/1908.08526) — the transfer to RL: cross-fitted q-functions and marginal density ratios give an efficient, doubly robust off-policy value estimator under the same fourth-root rate logic.

**Why this matters** — Many questions are about one number — a treatment effect, an elasticity, a policy value — while the data are confounded by many covariates whose effect is unknown and complicated. ML learners are good at those complicated parts, but plugging their predictions into the classical estimating equation for the one number gives an estimator whose bias shrinks more slowly than its standard error, so confidence intervals are wrong. This paper is the reference that shows the fix needs only two generic ingredients: an estimating equation whose first derivative in the nuisance is zero (Neyman orthogonality), and cross-fitting so that nuisance fits never see the observations on which they are evaluated. The transferable lesson: when a learned model is an intermediate step toward a scalar you want to report with error bars, the estimator — not the learner — should be designed so that learner errors enter only as products of two errors.

**Core ideas**

*The problem.* Data `W = (Y, D, X)`, i.i.d., sample size `N`. The target `θ_0` is low-dimensional; the nuisance `η_0` (regression functions, propensity scores) may be infinite-dimensional or high-dimensional relative to `N`. `θ_0` is identified by a moment condition

```
E_P[ ψ(W; θ_0, η_0) ] = 0                                             (2.1)
```

The running example is the partially linear regression (PLR) model

```
Y = D θ_0 + g_0(X) + U,     E[U | X, D] = 0
D = m_0(X) + V,             E[V | X]    = 0                           (1.1)–(1.2)
```

`g_0` is the confounding effect of `X` on the outcome, `m_0(X) = E[D | X]` how covariates drive the treatment; `V` is the part of `D` not explained by `X`.

*Why plug-in fails.* The naive estimator learns `ĝ_0` (e.g. by alternating a random forest on `Y − Dθ` with OLS for `θ`) and then solves the non-orthogonal equation `E_n[(Y − Dθ − ĝ_0(X)) D] = 0`:

```
θ̂_0 = ( (1/n) Σ D_i² )^{-1} (1/n) Σ D_i (Y_i − ĝ_0(X_i))              (1.3)

√n (θ̂_0 − θ_0) = a + b
  a = ( (1/n) Σ D_i² )^{-1} (1/√n) Σ D_i U_i                 → normal, fine
  b = ( (1/n) Σ D_i² )^{-1} (1/√n) Σ D_i (g_0(X_i) − ĝ_0(X_i))   regularisation bias
```

Because `D` depends on `X` through `m_0`, the error `g_0 − ĝ_0` does not average out against `D`. If `ĝ_0` converges at rate `n^{−φ_g}` with `φ_g < 1/2` — typical for any regularised learner in high dimension — then `b` is of order `√n · n^{−φ_g} → ∞`. The estimator is consistent but its bias dominates the standard error, so nominal 95% intervals undercover badly (Figure 1, left panel: random forest nuisance, histogram visibly shifted right).

*Neyman orthogonality.* The fix is to change the score so that a small error in `η` has no first-order effect on the moment:

```
∂_η E_P[ ψ(W; θ_0, η_0) ] [η − η_0] = 0     for all η in a realisation set T_N      (2.3, Def. 2.1)
```

(a Gateaux derivative in direction `η − η_0`). Definition 2.2 relaxes this to `|…| ≤ λ_N = o(N^{−1/2})`, which is what you get with approximately sparse or slightly misspecified models. For the PLR, two orthogonal scores are given:

```
ψ(W; θ, η) = ( Y − Dθ − g(X) ) ( D − m(X) ),             η = (g, m)          (4.3)
ψ(W; θ, η) = ( Y − ℓ(X) − θ (D − m(X)) ) ( D − m(X) ),   η = (ℓ, m)          (4.4)
ℓ_0(X) = E[Y | X],   m_0(X) = E[D | X]
```

Score 4.4 is Robinson's (1988) residual-on-residual regression: `θ̌ = Σ V̂_i (Y_i − ℓ̂(X_i)) / Σ V̂_i²`, `V̂ = D − m̂(X)`. Its advantage over 4.3 in practice is that `ℓ_0` and `m_0` are plain regressions that any off-the-shelf learner can fit, while `g_0` in 4.3 requires knowing `θ`. With orthogonalisation the decomposition becomes

```
√n (θ̌_0 − θ_0) = a* + b* + c*
  a* = (E V²)^{-1} (1/√n) Σ V_i U_i                                   → N(0, Σ)
  b* = (E V²)^{-1} (1/√n) Σ (m̂_0(X_i) − m_0(X_i)) (ĝ_0(X_i) − g_0(X_i))
       ≤ √n · n^{−(φ_m + φ_g)}
  c* = remainder terms such as (1/√n) Σ V_i (ĝ_0(X_i) − g_0(X_i))
```

The key change is `b*`: the nuisance errors now appear as a *product*. If both converge faster than `n^{−1/4}`, or one fast enough to compensate the other, `b* → 0`. Formally (Assumption 4.1(e), score 4.3):

```
‖m̂_0 − m_0‖_{P,2} · ‖ĝ_0 − g_0‖_{P,2} ≤ δ_N N^{−1/2},   δ_N → 0
```

and for score 4.4, `‖m̂ − m_0‖ · (‖m̂ − m_0‖ + ‖ℓ̂ − ℓ_0‖) ≤ δ_N N^{−1/2}`. The general crude sufficient condition is nuisance rate `ε_N = o(N^{−1/4})` (eq. 3.8); if second-order cross-derivatives vanish (e.g. PLR with known `m_0`), mere consistency `ε_N = o(1)` suffices. Under sparsity the product condition becomes `s_g · s_m ≪ N` (Remark 4.3), weaker than `s_g² + s_m² ≪ N` needed without splitting.

*Where orthogonal scores come from.* Section 2.2 gives recipes. Neyman's original construction for a likelihood or criterion `ℓ(W; θ, β)` with finite-dimensional nuisance `β`: project out the nuisance direction,

```
ψ(W; θ, β) = ∂_θ ℓ(W; θ, β) − μ ∂_β ℓ(W; θ, β),     μ_0 = J_θβ J_ββ^{-1}
```

where `J` is the Hessian (Jacobian of the expected score) blocks. Concentrating-out (2.2.3) takes `β_θ = argmax_β E[ℓ(W; θ, β)]` and uses the total derivative `dℓ(W; θ, β_θ)/dθ`; for PLR this yields score 4.3. The influence-function route (2.2.5) adds to a naive score the correction term from first-step estimation of the nuisance function. The efficient-score / doubly robust scores from classical semiparametrics are special cases, so DML is less a new estimator family than a recipe for using known orthogonal scores with ML.

*Cross-fitting.* Orthogonality kills `b`, but `c*` still contains terms like `(1/√n) Σ V_i (ĝ_0(X_i) − g_0(X_i))`. If `ĝ_0` was fitted on the same `X_i, Y_i`, its error is correlated with `V_i` through overfitting, and controlling this needs Donsker-type entropy conditions that fail for forests, boosting or deep nets in high dimension. If `ĝ_0` is fitted on an independent subsample, the term has conditional mean zero and variance `(1/n) Σ (ĝ_0 − g_0)² → 0`, so it vanishes with no complexity restriction at all. Figure 2 illustrates this with a deliberately overfit learner `ĝ(X_i) = g_0(X_i) + (Y_i − g_0(X_i)) / N^{1/2−ε}`: the full-sample estimator is shifted, the two-fold cross-fitted one is centred. Plain splitting wastes half the data for the final step; cross-fitting swaps roles and averages, recovering full efficiency.

```
Input: data (W_i)_{i=1..N}, K folds, learners for η, orthogonal score ψ
Randomly partition [N] into I_1, ..., I_K of size n = N/K;  I_k^c = [N] \ I_k
for k = 1..K:
    η̂_k ← learner fitted on (W_i)_{i ∈ I_k^c}                 # never sees fold k
DML1:  θ̌_k solves (1/n) Σ_{i∈I_k} ψ(W_i; θ, η̂_k) = 0;   θ̃ = (1/K) Σ_k θ̌_k
DML2:  θ̃ solves (1/K) Σ_k (1/n) Σ_{i∈I_k} ψ(W_i; θ, η̂_k) = 0     # pooled, recommended
```

The authors recommend DML2 (more stable in small folds because the score is solved once) and `K = 4` or `5`. For a linear score `ψ(W; θ, η) = ψ^a(W; η) θ + ψ^b(W; η)` the variance estimator is

```
σ̂² = Ĵ_0^{-1} [ (1/K) Σ_k E_{n,k}[ ψ(W; θ̃, η̂_k) ψ(W; θ̃, η̂_k)' ] ] (Ĵ_0^{-1})'
Ĵ_0 = (1/K) Σ_k E_{n,k}[ ψ^a(W; η̂_k) ]
```

Theorem 3.1 states that DML1 and DML2 are first-order equivalent, asymptotically normal, and that the result holds uniformly over a class of data-generating processes, which is what makes the intervals honest rather than pointwise.

*Repeated splits.* A single random partition adds randomness to the estimate. Section 3.4 repeats DML `S` times and reports the median `θ̃^{med} = median_s θ̃^s`, with variance `median_s { σ̂_s² + (θ̃^s − θ̃^{med})(θ̃^s − θ̃^{med})' }` (for vectors, the matrix with median operator norm, which stays positive semidefinite). The second term inflates the SE by the split-to-split spread. The median is preferred to the mean because one bad split (e.g. an unlucky fold for a forest) can move the mean a lot.

*Treatment-effect models.* For binary `D` with fully heterogeneous effects (the "interactive" model `Y = g_0(D, X) + U`, `D = m_0(X) + V`), the ATE score is the familiar augmented inverse-propensity-weighted (AIPW) score:

```
ψ_ATE(W; θ, η) = g(1,X) − g(0,X) + D (Y − g(1,X)) / m(X)
                 − (1 − D)(Y − g(0,X)) / (1 − m(X)) − θ,        η = (g, m)     (5.3)

ψ_ATTE(W; θ, η) = D (Y − g(0,X)) / p − m(X)(1 − D)(Y − g(0,X)) / (p (1 − m(X))) − D θ / p   (5.4)
```

with `p_0 = E[D]`. ATTE needs no model of `g(1, X)`. Assumption 5.1 imposes overlap `ε ≤ m_0(X) ≤ 1 − ε` a.s., moments `‖Y‖_{P,q} ≤ C` for `q > 2`, and the product rate `‖m̂ − m_0‖ · ‖ĝ − g_0‖ ≤ δ_N N^{−1/2}`. Theorem 5.1: the estimator attains Hahn's (1998) semiparametric efficiency bound. Remark 5.2 notes that with a known propensity (an RCT) only consistency of `ĝ` is needed. The LATE score (Section 5.2) is the ratio of two AIPW-type contrasts with the instrument `Z` in place of `D`, nuisance `η = (μ, m, p)` with `μ(z, X) = E[Y | Z=z, X]`, `m(z, X) = E[D | Z=z, X]`, `p(X) = P(Z=1 | X)`:

```
ψ_LATE = { μ(1,X) − μ(0,X) + Z (Y − μ(1,X))/p(X) − (1 − Z)(Y − μ(0,X))/(1 − p(X)) }
       − { m(1,X) − m(0,X) + Z (D − m(1,X))/p(X) − (1 − Z)(D − m(0,X))/(1 − p(X)) } θ
```

(The extracted text I read showed `μ(1,X)` in the third outcome term; that cannot be right, since that term re-centres the `Z = 0` arm, so check the PDF.) Assumption 5.2 adds instrument strength `E[m_0(1,X) − m_0(0,X)] ≥ c` and `q > 4`.

*Empirical results.* No benchmark against competing methods; the point is robustness of conclusions across learners. Setup throughout: 100 random splits aggregated by the median, `K = 2` and `K = 5`, seven nuisance learners (data-driven-penalty Lasso on 96 constructed controls, a CV-pruned CART tree, a 1000-tree random forest, CV-tuned boosting, a tiny neural net with 2 hidden units, a CV-weighted ensemble, and "Best", which picks the best learner per nuisance function).
- *Table 1, Pennsylvania reemployment bonus on log unemployment duration:* ATE estimates between about −0.07 and −0.09, SE about 0.036, significant at 5% for all learners; the two SE versions barely differ.
- *Table 2, 401(k) eligibility on net financial assets:* interactive model with propensity trimming at 0.01/0.99 gives roughly $7,700–$8,100 (5-fold); partially linear about $8,200–$9,200. The no-controls difference is $19,559 (SE 1,413), so flexible controls more than halve the effect.
- *Table 3, 401(k) participation, LATE with eligibility as instrument:* about $8,900–$11,800, versus $13,102 (SE 1,922) for linear IV. Lasso's split-adjusted SEs are much larger than its median SEs; the authors attribute this to linear models extrapolating badly on the small auxiliary folds.
- *Table 4, institutions on GDP per capita (Acemoglu–Johnson–Robinson, 64 countries):* 0.73–1.00 with SE 0.17–0.46, all significant, versus the original 1.10 (SE 0.46). Here 5-fold SEs are larger than 2-fold for every learner but Lasso — the number of folds has no predictable effect on precision, which the authors state themselves.

*Caveats.*
- All guarantees are asymptotic. With `N = 64` (AJR) the fourth-root rate conditions are hard to take literally; the split-adjusted SEs are the honest number there.
- The rate conditions are assumed, not verified, for forests, boosting and neural nets; the paper says the conditions are not the sharpest possible. Whether a given learner reaches `o(N^{−1/4})` on a given problem is an empirical question the method cannot answer.
- Independence across observations is essential: cross-fitting works because fold `k` is independent of the data used to fit `η̂_k`. With time series, panel or trajectory data the folds must be blocks (my remark; the paper treats i.i.d. data).
- Trimming the propensity at 0.01/0.99 in Table 2 silently changes the estimand to the trimmed population (my inference; the paper does not discuss this).
- "Best" picks learners on the same data. This is fine asymptotically as long as the selected learner satisfies the rate conditions, but there is no finite-sample guarantee for the selection step.
- The simulation figures in the introduction are illustrative; as far as I could read, the main text does not give their sample size, dimension or number of replications.

**A small example**

Both experiments below were run with a short NumPy script (`python3 -I`, seed 0). Model: `X ~ N(0,1)`, `m_0(x) = tanh(2x)`, `g_0(x) = 2 tanh(2x) + x`, `D = m_0(X) + 0.5 ε_1`, `Y = 0.5 D + g_0(X) + ε_2`, so `θ_0 = 0.5`, `N = 400`.

*Experiment 1: regularisation bias (Figure 1 analogue), 1,000 replications.* The learner is k-nearest-neighbour regression with heavy smoothing (`k = 60` on the full sample; `k = 30` on each half for 2-fold cross-fitting, the same fraction of the sample). The naive estimator backfits `ĝ` on `Y − Dθ` and `θ` by eq. 1.3 for 20 iterations on the full sample. DML2 uses score 4.4:

```
θ̌ = Σ_i V̂_i (Y_i − ℓ̂(X_i)) / Σ_i V̂_i²,   V̂_i = D_i − m̂(X_i),   ℓ̂, m̂ cross-fitted
SE = sqrt( mean(ψ_i²) / mean(V̂_i²)² / N ),  ψ_i = (Y_i − ℓ̂(X_i) − θ̌ V̂_i) V̂_i
```

| estimator | mean of θ | bias | sd |
|---|---|---|---|
| naive plug-in (full sample) | 0.887 | +0.387 | 0.112 |
| DML2, 2-fold | 0.506 | +0.006 | 0.107 |

The naive bias is 3.5 standard deviations, so even an interval of the correct width would be centred far from `θ_0`. DML2's interval covers in 94.2% of replications. The mechanism (my reading): oversmoothing flattens the steep part of `tanh(2x)` in `ĝ`, and the leftover `g_0 − ĝ` is correlated with `D` through `m_0`, which is term `b`. In DML the same flattening hits both `ℓ̂` and `m̂`, and only the product of their errors survives. On a single dataset (seed 1): OLS of `Y` on `D` without controls gives 2.534, naive 0.807, DML2 0.398 with SE 0.100.

*Experiment 2: overfitting bias (Figure 2 analogue), 2,000 replications.* Use the true `m_0` and the paper's overfit learner with `ε = 0.2`, i.e. `ĝ(X_i) = g_0(X_i) + c (Y_i − g_0(X_i))` with `c = 400^{−0.3} = 0.166`, in score 4.3. Off-sample, the memorised function returns its nearest training neighbour's memorised noise.

| | mean of θ | bias | sd |
|---|---|---|---|
| full sample | 0.416 | −0.084 | 0.084 |
| 2-fold cross-fit | 0.499 | −0.001 | 0.103 |

On the full sample `Y − ĝ = (1 − c)(Y − g_0)`, so the estimator is about `(1 − c) θ_0 = 0.417`, matching the simulation: the learner has absorbed part of the treatment effect into `ĝ`. Cross-fitting removes the bias at the price of a larger sd, because off-sample predictions carry someone else's noise. A side observation: plain k-NN with `k = 2` including the point itself, used without splitting in score 4.4, was *not* biased here (mean 0.501), because its leak reduces to differencing with a neighbour. Overfitting hurts only when the leaked noise correlates with the score; cross-fitting is the insurance that makes you not have to check.

**How it connects**

- [Theoretical Foundations of Conformal Prediction (Angelopoulos et al., 2024)](../conformal-prediction/2024-angelopoulos-conformal-foundations.md): split conformal and DML use sample splitting for the same reason — a score fitted on data A is evaluated on independent data B, which turns a hard dependence problem into an easy conditional one. The difference is that conformal gives finite-sample marginal coverage of a *prediction*, while DML gives asymptotic coverage of a *parameter*. Both break under dependence between folds.
- [Beyond Calibration: grouping loss (Perez-Lebel et al., 2023)](../../machine-learning/calibration/2023-perez-lebel-grouping-loss.md): estimating calibration or grouping loss is estimating a functional of a regression (`E[Y | f(X)]` or `E[Y | X]`) with a learned nuisance, so plug-in estimators of these losses face exactly the `a + b` problem. My inference: for the **calibration taxonomy paper**, "is the estimator of the calibration measure first-order insensitive to errors in the recalibration map?" is a useful axis; orthogonal scores plus cross-fitting are the generic way to get confidence intervals for calibration error rather than point estimates.
- **MuZero / model-based RL (my inference):** MuZero's value head is a plug-in estimate of a policy value built from a learned model — the analogue of eq. 1.3. Kallus & Uehara's double RL shows how to correct it: combine a learned q-function with learned state-action density ratios in a doubly robust score, cross-fit by *episode* (transitions within an episode are dependent), and the value error enters only as q-error × ratio-error. This is the right tool to evaluate a new topology policy offline from logged Grid2Op/L2RPN or PPtopogym trajectories with an honest confidence interval, instead of trusting the learned model's own value estimate.
- **Power grid topology control (my inference):** "what does a bus-split action do to line loading?" estimated from operational logs is a confounded treatment-effect question — operators act precisely when overloads occur. The ATE/ATTE scores (5.3, 5.4) with the operator policy as propensity are the textbook approach; the overlap condition `ε ≤ m_0(X) ≤ 1 − ε` will be violated for actions operators never take in some states, which tells you where such data cannot answer the question.
- **RL theory:** Neyman orthogonality, the product-rate condition, and semiparametric efficiency bounds are the language in which the off-policy evaluation efficiency results are stated; this paper is the most readable entry point to that toolkit.

**Check yourself**

1. In the PLR, why does sample splitting alone not save the naive estimator (eq. 1.3), and why does orthogonality alone not suffice for a random forest nuisance?
2. Verify that score 4.4 is Neyman-orthogonal with respect to `m`, and show that the non-orthogonal score `(Y − Dθ − g(X)) D` is not orthogonal with respect to `g`.
3. In a randomised experiment where the propensity `m_0` is known and used exactly in the ATE score 5.3, what happens if `ĝ` is a poor (even inconsistent) learner? What do you lose, and what do you keep?

<details><summary>Answers</summary>

1. Splitting makes the nuisance independent of the evaluation sample, which removes the overfitting term `c*`, but term `b = (1/√n) Σ D_i (g_0 − ĝ_0)(X_i) / …` stays: `ĝ_0` is still regularised, its error is still correlated with `D` through `m_0`, and `√n · n^{−φ_g}` still diverges. Conversely, orthogonality turns `b` into the product term `b*`, but without splitting the remainder `c*` contains sums like `Σ V_i (ĝ − g_0)(X_i)` where `ĝ` depends on the same `V_i` and `U_i`; bounding these uniformly needs Donsker/entropy conditions that flexible learners such as forests in high dimension do not satisfy (Figure 2's overfit learner shows the resulting bias).
2. For score 4.4 at the truth, `Y − ℓ_0(X) − θ_0 (D − m_0(X)) = U`, since `ℓ_0 = θ_0 m_0 + g_0`. Perturb `m` by `t·Δ(X)`: the derivative at `t = 0` is `E[θ_0 Δ(X) V] − E[U Δ(X)] = θ_0 E[Δ(X) E[V | X]] − E[Δ(X) E[U | X]] = 0`. (With respect to `ℓ` it is `−E[Δ(X) V] = 0`.) For `(Y − Dθ − g(X)) D`, perturbing `g` by `tΔ` gives `−E[Δ(X) D] = −E[Δ(X) m_0(X)]`, which is non-zero whenever the treatment depends on covariates — exactly the confounded case.
3. The bias of the AIPW score is proportional to the product `(m̂ − m_0) × (ĝ − g_0)`; with `m̂ = m_0` the product is zero, so the estimator stays consistent and asymptotically normal even with a bad `ĝ` (Remark 5.2: only consistency of `ĝ` is needed for efficiency). What you lose with a poor `ĝ` is variance: the residuals `Y − ĝ` stay large, so the interval is wider than the Hahn efficiency bound. This is the doubly robust property: correct propensity or correct outcome model is enough for consistency, both are needed for efficiency.

</details>
