---
title: "On the Usefulness of the Fit-on-the-Test View on Evaluating Calibration of Classifiers"
authors: ["Markus Kängsepp", "Kaspar Valk", "Meelis Kull"]
year: 2025
venue: "Machine Learning (Springer), ECML-PKDD journal track; DOI 10.1007/s10994-024-06652-6 (arXiv v1 Mar 2022, v4 Feb 2025)"
link: "https://arxiv.org/abs/2203.08958"
added: 2026-12-06
category: "machine-learning/calibration"
tags: ["calibration", "ece", "calibration-evaluation", "reliability-diagrams", "binning", "cross-validation", "post-hoc-calibration", "beta-calibration", "temperature-scaling", "piecewise-linear"]
---

# Fit-on-the-test — binned ECE is secretly a post-hoc calibrator fitted on the test set, so any calibrator can be an ECE estimator, and the number of bins can be chosen by cross-validation

**Main reference:** [On the Usefulness of the Fit-on-the-Test View on Evaluating Calibration of Classifiers — M. Kängsepp, K. Valk & M. Kull (2025), Machine Learning (ECML-PKDD journal track)](https://arxiv.org/abs/2203.08958) — about 30 pages of main text plus long appendices (A–G), from the University of Tartu. Read closely: Section 2 (true calibration map `c*`, true calibration error `CE`, binned `ECE`), Section 3 (the fit-on-the-test definition, Theorem 2 showing binned ECE is a special case, and the cross-validation rule for the bin count) and Section 4 (the PL and PL3 families). Section 5 defines what "good evaluator" means in three separate senses; keep those definitions at hand for Section 6. In Section 6 read Table 1 (calibrator quality `|ĉ − c*|`), Table 2 (reliability-diagram quality) and Table 3 (`|ECE − CE|` and rank correlation) slowly, and keep in mind that "true" means an isotonic fit on one million held-out CIFAR-5m points. Skim Appendices B (proofs), C (implementation), D (data). Appendix F holds the per-test-size tables; Appendix G lists limitations. The arXiv HTML render I used is truncated inside Appendix F, so a few cells below come from the abstract or are marked missing. Code: [markus93/fit-on-the-test](https://github.com/markus93/fit-on-the-test).

**Further reading:**
- [Mitigating Bias in Calibration Error Estimation — R. Roelofs, N. Cain, J. Shlens & M. C. Mozer (2022), AISTATS](https://arxiv.org/abs/2012.08668) — the main baseline for choosing the bin count: ECE_sweep takes the largest equal-mass bin count that keeps the diagram monotone. This paper replaces that heuristic with cross-validation.
- [Verified Uncertainty Calibration — A. Kumar, P. Liang & T. Ma (2019), NeurIPS](https://arxiv.org/abs/1909.10155) — source of the debiased binned ECE estimator used here, and of the scaling-binning calibrator (ScaleBin in Table 1). It also shows that the calibration error of scaling methods cannot be measured by binning; that negative result is what the fit-on-test view sidesteps by fitting a parametric map.
- [Beta calibration — M. Kull, T. Silva Filho & P. Flach (2017), AISTATS](https://proceedings.mlr.press/v54/kull17a.html) — the three-parameter family `logit ĉ = a ln p − b ln(1−p) + c` that does well as an evaluator in Table 3. PL3 with two pieces approximates it.

**Why this matters** — Every paper reports ECE with 15 equal-width bins, and every reader knows that number moves with the bin count, the binning scheme and the test size. Behind it sits an estimation problem: the quantity we want is `CE = E|c*(p̂) − p̂|`, where `c*` is an unknown regression of the label on the score, and we have to estimate it from a finite test set. Calibration *methods* are estimators of exactly that regression, but they are fitted on validation data and never used for evaluation. This paper connects the two: it proves that binned ECE *is* "fit a particular calibration family on the test set, then measure its distance to the identity". Once that is accepted, the choice of bins becomes a model-selection problem and can be solved by cross-validation, and any smooth calibration family can replace bins. The transferable lesson is that "how to evaluate calibration" and "how to calibrate" are the same regression problem. That includes the approximation/estimation trade-off and the risk of overfitting, which here is overfitting to the *test* set.

**Core ideas**

*Setup.* A binary task, or a one-vs-rest or top-label confidence reduction of a multiclass task. Score `p̂ = f(x) ∈ [0,1]`, label `y ∈ {0,1}`, test set `(p̂_i, y_i)`, `i = 1..n`.

```
c*(p) = E[Y | P̂ = p]                     true (canonical) calibration map
CE^(α) = E[ |c*(P̂) − P̂|^α ]               true calibration error (α = 1 absolute, α = 2 squared)
ECE_B^(α) = (1/n) Σ_k n_k |ȳ_k − p̄_k|^α     binned estimator: bins B_k with n_k points,
                                          mean label ȳ_k, mean score p̄_k
```

Bins are equal-width (EW) or equal-size/equal-mass (ES). Debiased variants follow Kumar et al. (2019).

*The fit-on-the-test paradigm (Sec. 3).* Pick a family `C` of maps `[0,1] → [0,1]` and a strictly proper loss `l` (Brier or log-loss). Then

```
ĉ = argmin_{c ∈ C} (1/n) Σ_i l(c(p̂_i), y_i)        fit on the TEST set
ECE_C^(α) = (1/n) Σ_i |ĉ(p̂_i) − p̂_i|^α            distance of the fitted map to the identity
```

Why a proper loss: Theorem 1 says that, for any Bregman divergence `d`, the difference in expected loss between two candidate maps equals the difference in their divergence to `c*`. Minimising the empirical proper loss is therefore a consistent way to get close to `c*`. That is the usual justification for post-hoc calibration, here reused for evaluation.

*Binned ECE is a special case (Theorem 2).* Take the family `C_(B,H,1)` of functions that, on each bin `B_k`, are a line of **slope 1** with a free height:

```
c(p) = p + h_k   for p ∈ B_k            (one free parameter h_k per bin)
squared loss ⇒ ĥ_k = mean over bin of (y_i − p̂_i) = ȳ_k − p̄_k
⇒ ĉ(p̂_i) − p̂_i = ȳ_k − p̄_k for every i in bin k  ⇒  ECE_C^(α) = ECE_B^(α)
```

The slope-1 choice is the non-obvious part. A flat (piecewise-constant) map would give `ĉ(p̂_i) − p̂_i = ȳ_k − p̂_i`, which varies inside the bin and does **not** reproduce ECE. Only "parallel to the diagonal" makes every point in the bin have the same gap `ȳ_k − p̄_k`. The paper turns this into a visual: *tilted-roof reliability diagrams*, whose bar tops have slope 1, so the vertical distance from each roof to the diagonal is that bin's calibration error. With equal-mass bins the area between roofs and diagonal equals ECE. (In the published version these are called diagonal-filled diagrams.)

*Consequence 1: choose the bin count by cross-validation (Sec. 3).* If ECE is a fitted model, the number of bins is a hyperparameter and can be picked by held-out proper loss *within* the test set. Procedure as described: 10-fold CV over candidate bin counts (1–16 for PL; capped at 6 when `n = 1000`); score each candidate by the CV loss of the fitted family; among candidates whose CV loss is within 0.1 % (relative) of the best, take the smallest. Predictions of the 10 fold models are averaged rather than refitting on all data. The text I could read is clear that PL uses cross-entropy; for ES_CV it does not say clearly whether the CV loss is Brier or cross-entropy. Note what CV does and does not do here: it selects complexity, but the reported ECE is still computed from a map fitted on the same test points it is evaluated on. It is model selection, not cross-fitting.

*Consequence 2: any calibrator is an evaluator.* Platt, beta, isotonic, splines (Gupta et al. 2021), KDE (Zhang et al. 2020) and ScaleBin all plug into `ECE_C`. The paper adds two families designed for this role:

```
PL  (probability space): continuous piecewise-linear ĉ on [0,1] with b pieces;
     parameters: b−1 free interior breakpoints + b+1 node heights (slopes follow);
     b chosen by CV; fitted with cross-entropy.
PL3 (logit–logit space): same construction on logit(p) → logit(ĉ), logistic at the output.
     b = 1  ⇒ logit ĉ = a·logit p + c  (temperature scaling / Platt on logits)
     b = 2  ⇒ approximates beta calibration logit ĉ = a ln p − b ln(1−p) + c,
              whose logit–logit slope tends to a near p→0 and b near p→1;
              PL3 lets the kink move instead of fixing it at 0.5
```

Implementation: breakpoints via softmax plus cumulative sum (keeps them ordered), heights via a logistic, identity initialisation, Adam at learning rate 0.01, up to 1500 epochs, early stopping with patience 20, batch size `max(n/4, 512)`. Why piecewise linear: few parameters (low variance), yet flexible enough to follow kinks that Platt or beta cannot. Appendix F notes that Platt and beta both fail on a "stairs"-shaped true map.

*What "good evaluator" means (Sec. 5).* Three separate criteria, and the winner differs per criterion:
- *Reliability diagram:* `|ĉ_M − c*|` averaged over test points. This asks how well the fitted map draws the true curve.
- *ECE estimate:* `|ECE_M − CE|`. This asks how close the number is.
- *Ranking:* Spearman correlation between the ECE ranking and the true CE ranking of several calibrated variants of the same model.

For *calibrators* (fitted on validation data, Table 1) they report `CMEE = E[d(ĉ(P̂), c*(P̂))]`, the map estimation error. They note it equals the calibration error after calibration (CEAC) plus an extra non-negative term (Theorem 3), so getting the map right is stricter than merely ending up calibrated.

*Benchmark: pseudo-real data (Sec. 6).* The problem with evaluating evaluators is that `c*` is unknown on real data. CIFAR-5m (Nakkiran et al. 2021) is about 5 million DDPM-generated CIFAR-10-like images, so the authors can afford one million held-out points per model and estimate `c*` by isotonic regression on them. (Appendix F checks 100-bin equal-size alternatives and reports only minor differences.) Models: ResNet-110, WideNet-32 and DenseNet-40, trained on 45k images, with 5k for fitting multiclass calibrators. Tasks: cars-vs-rest, cats-vs-rest, dogs-vs-rest and top-label confidence. Test sizes 1k, 3k and 10k, 5 seeds each.

*Results.*
- Table 1 (calibrators, `|ĉ − c*| ×10³`): PL3 is best in every case I could read. On the confidence task: PL3 8.5, ScaleBin 8.7, isotonic 11.6, PL 15.4. The margin over ScaleBin is small.
- Table 2 (reliability diagrams, averaged over six calibrated variants): PL 6.27, PL3 7.27, ES_CV 8.53, ES_15 9.48. On confidence: PL 9.91, PL3 10.72, ES_sweep 10.96. The authors' reading is that PL3 wins when the model is far from calibrated and PL when it is nearly calibrated. Cross-validated bins (ES_CV) beat the default 15 bins.
- Table 3 (`|ECE − CE| ×10³`, one-vs-rest / confidence): PL3 2.59 / 4.73, PL 2.87 / 5.24, beta 2.9 / 4.39, ES_sweep 3.24 / 5.14, Platt 3.63 / 5.83, ES_CV 3.66 / 6.37, isotonic 3.8 / 7.2, spline 4.16 / 7.39. The text also credits ES_15 as accurate, but that column is illegible in the render I had. So for the number itself, beta and PL3 are best, and ES_CV is *worse* than ES_sweep. The authors note that regularising the bin count improves the curve but makes `|ECE − CE|` worse.
- Ranking: isotonic fit-on-test is best (rank correlation 0.552 one-vs-rest, 0.657 confidence) against ES_CV (0.443 / 0.563). IOP, an intra-order-preserving method, is negative (−0.043 / −0.095).
- By test size (Appendix F, ResNet-110 only): beta is best at 1k (3.12 ×10³); 20 and 25 equal-size bins are best at 3k (2.22) and 10k (1.39). This is consistent with the bias–variance picture: more data, more bins.

*Caveats.*
- **Test-time overfitting.** Fitting on the test set pulls `ĉ` toward the observed labels, so `ECE_C` is biased, typically upward for a calibrated model. Debiasing exists for binned ECE (Kumar et al.) but, as the authors say, not for ECE_PL or ECE_PL3; it is left as future work. The cross-validation step controls the *complexity* of the fit, not this in-sample bias (see the toy below).
- **The ground truth is itself a fit.** "True" `c*` is isotonic regression on one million points from a single generative dataset, with three architectures and three one-vs-rest tasks. Isotonic's own staircase bias could favour evaluators with similar shape; the authors check against 100-bin alternatives but do not quantify how much rankings would move.
- **No single winner.** Best curve (PL), best number (beta/PL3), best ranking (isotonic), and best at large n (many bins) are different methods. The paper's honest conclusion is that the evaluator should match the use, but practitioners wanting one default get none.
- **Unstated or unclear details.** The CV loss for ES_CV, and how Table 2's "All" row averages, are not clear in the text I read. PL/PL3 have only been tested on neural-network outputs (Appendix G), and running time with 10-fold CV over 16 bin counts is high. The authors suggest 3- or 5-fold CV and fewer candidates.
- No distribution shift; all tasks are binary reductions, and full multiclass (canonical) calibration is not addressed.

**A small example**

Synthetic overconfident model. `p̂ ~ Beta(2,2)`, true map `c*(p) = σ(0.5 · logit p)`, which flattens the scores toward 0.5 and crosses the diagonal at 0.5. True `CE^(1) = 0.0823` (Monte Carlo with 2·10⁶ points). Computed with NumPy (`fot_toy.py`, `fot_toy2.py`, scratchpad); equal-size bins throughout.

*Theorem 2, numerically.* On one test set (n = 1000), fitting the slope-1 family with squared loss and measuring distance to the identity gives exactly the binned ECE: 0.086937 for 5 bins and 0.106489 for 15 bins, identical to six decimals.

*Bin count as bias–variance trade-off* (n = 1000, 300 repetitions; n = 10,000, 100 repetitions):

```
                 n = 1000                              n = 10000
            mean ECE   bias      mean |ECE−CE|     mean ECE   bias      mean |ECE−CE|
ES_1         0.0124   −0.0699      0.0699           0.0039   −0.0784      0.0784
ES_5         0.0849   +0.0026      0.0111           0.0804   −0.0019      0.0044
ES_15        0.0932   +0.0109      0.0135           0.0827   +0.0004      0.0038
ES_50        0.1154   +0.0331      0.0331           0.0855   +0.0032      0.0044
ES_CV        0.0880   +0.0057      0.0122           0.0821   −0.0002      0.0040
  (CV: 10-fold, candidates 1–16, 0.1 % tie rule; median chosen b = 4 and 5)
logit fit    0.0826   +0.0003      0.0097           0.0826   +0.0003      0.0032
  (fit-on-test with logit ĉ = a·logit p + c, i.e. one-piece PL3; mean fitted slope 0.503 / 0.500)
```

One bin cancels the over- and under-confident halves, so ECE is nearly zero. Many bins add noise, which `|·|` turns into positive bias. CV lands in between, slightly better than the default 15 at n = 1000. A parametric family that contains `c*` wins clearly. That is the paper's argument for beta and PL3 at small n, and also its weakness: here the family is correct by construction.

*A perfectly calibrated model* (`c* = identity`, true CE = 0, n = 1000, 300 reps): ES_1 0.0113, ES_5 0.0261, ES_15 0.0429, ES_50 0.0783, ES_CV 0.0198. Every fit-on-test estimate is positive, and CV halves the bias of 15 bins but does not remove it.

*Does cross-fitting fix the in-sample bias? (my extension, not in the paper).* For the squared error `CE^(2) = E[(c* − p)²]`, fit the slope-1 bins on K−1 = 4 folds and evaluate the one-step (orthogonal) score `2·d·(y − p) − d²` with `d = ĉ(p) − p` on the held-out fold. Its bias is exactly `−E[(ĉ − c*)²]`. With `n = 1000`:

```
                          true CE²   in-sample (b=5 / 15 / 50)        cross-fit (b=5 / 15 / 50)
calibrated  (c* = id)     0          +0.0011 / +0.0030 / +0.0099      −0.0013 / −0.0037 / −0.0122
overconfident (s = 0.5)   0.0089     +0.0007 / +0.0029 / +0.0117      −0.0018 / −0.0047 / −0.0143
```

Cross-fitting flips the sign of the bias but does not shrink it. Because the target is quadratic in `c*`, the "second-order" remainder is the whole variance of `ĉ`, and DML-style orthogonality buys nothing. For quadratic calibration functionals, the right correction is the U-statistic / variance-subtraction debiasing of Kumar et al. (Bröcker's estimator), not cross-fitting. Cross-fitting earns its keep only when the calibration functional is *linear* in the nuisance.

**How it connects**

- [`machine-learning/calibration/2023-perez-lebel-grouping-loss.md`](2023-perez-lebel-grouping-loss.md) — Perez-Lebel et al. show binning biases the calibration loss *down* (`CL_induced ≤ 0`). The ES_1 row above is the extreme case: merging over- and under-confident regions cancels them. Both papers treat calibration evaluation as estimation of a regression on the score; Perez-Lebel adds what no map of `S` can see (grouping loss).
- [`statistics/causal-inference/2018-chernozhukov-double-ml.md`](../../statistics/causal-inference/2018-chernozhukov-double-ml.md) — the paper's 10-fold CV is model selection inside the test set, not cross-fitting. The toy shows why cross-fitting alone does not debias a quadratic calibration error: the product-rate argument needs a functional that is linear in the nuisance.
- [`statistics/conformal-prediction/2024-angelopoulos-conformal-foundations.md`](../../statistics/conformal-prediction/2024-angelopoulos-conformal-foundations.md) — Chapter 12 there (ECE discontinuity, distance to calibration) is the theoretical counterpoint: binned and fit-on-test ECE are both sensitive to tiny perturbations of the scores, which is a reason to report a smooth family's ECE alongside binned ECE.
- **Calibration taxonomy paper:** this is the evaluation-side twin of the taxonomy. The same expressiveness/data-efficiency axes (approximation error vs. Rademacher-bounded estimation error) govern which family is the best *evaluator* at a given n. Appendix F's "beta best at 1k, many bins best at 10k" is the empirical version of that trade-off, and Theorem 2 gives binned ECE a precise place in the taxonomy as the slope-1 piecewise family. My inference: the estimation-error bounds for beta (as a GLM) and the PL3 hierarchy (b = 1 is temperature scaling, b = 2 approximates beta) can be reused directly to bound `|ECE_C − CE|`.
- **MuZero prior head (my inference):** `prior_top1_ece` with a fixed 15 bins on a modest calibration set is the ES_15 setting. With a few thousand states, report it alongside a fit-on-test ECE from beta or PL3 (or ES_CV), and draw the reliability diagram with slope-1 roofs. For `value_recalibration.py`, the paper's split is also useful: use one fitted family to recalibrate (on the calibration set) and another, possibly richer, to evaluate (on test).
- **Power grid topology control / RL theory:** none obvious beyond the above.

**Check yourself**

1. Why must the bins in Theorem 2 have slope-1 tops rather than flat tops for the fit-on-test ECE to equal the classical binned ECE? What would a flat-top family measure instead?
2. ES_CV picks the bin count by cross-validated proper loss on the test set. Explain why this improves the reliability diagram but can still leave a positive bias in ECE for a perfectly calibrated model, and why Table 3 shows ES_CV losing to ES_sweep on `|ECE − CE|`.
3. You have 1500 test states for the MuZero prior head. A colleague wants a single number and a diagram, and asks which evaluator to use. Using this paper, what do you recommend for each, and what caveat must accompany the number?

<details><summary>Answers</summary>

1. With slope 1, the fitted map in bin k is `p + (ȳ_k − p̄_k)`, so every point in the bin has the same gap to the identity, and averaging `|gap|^α` with weights `n_k/n` reproduces `ECE_B`. A flat top `ĉ = ȳ_k` gives gaps `ȳ_k − p̂_i` that vary within the bin. Their average absolute value is at least `|ȳ_k − p̄_k|` (Jensen), so it would measure ECE plus within-bin score spread, mixing calibration error with bin width.
2. CV selects the complexity that best predicts held-out labels, which is what a good curve needs. But the final ECE is computed from a map fitted on the same test points. The fitted heights then contain sampling noise, and `|·|` or `(·)²` turns noise into positive error even when `c* = id` (0.020 in the toy). The proper-loss optimum for predicting `y` is not the optimum for estimating the scalar `E|c* − p|`. The two criteria weigh bias and variance differently, which is why the authors observe that regularising the bin count helps the curve and hurts the ECE estimate.
3. Diagram: PL (or PL3 if the model is far from calibrated), drawn as a curve, or ES_CV with slope-1 roofs. Number: at about 1k–1.5k points, beta or PL3 fit-on-test ECE did best in the paper, with binned ECE only competitive at larger n. Caveat: the number is fitted on the test set and not debiased, so it is biased (upward near calibration). Report it with its evaluator family, and preferably next to a debiased binned estimate or a bootstrap interval. The paper's evidence comes from CIFAR-5m vision models, not RL priors, so treat the ranking of evaluators as a prior, not a guarantee.

</details>
