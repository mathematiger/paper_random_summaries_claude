---
title: "Truthful Calibration Errors for Multi-Class Prediction"
authors: ["Yuxuan Lu", "Yifan Wu", "Jason Hartline", "Lunjia Hu"]
year: 2026
venue: "NeurIPS 2026 (per the PDF header; OpenReview id q98y9pHu2F). arXiv 2510.06388, v1 Oct 2025 under the title 'Making and Evaluating Calibrated Forecasts'"
link: "https://arxiv.org/abs/2510.06388"
added: 2026-12-16
category: "machine-learning/calibration"
tags: ["calibration", "ece", "truthfulness", "proper-scoring-rules", "multiclass-calibration", "classwise-calibration", "confidence-calibration", "binning", "blackwell-dominance", "temperature-scaling"]
---

# Truthful calibration errors — square the binned residuals instead of taking their absolute value, and a calibration error stops rewarding predictors that pool their forecasts to look calibrated

**Main reference:** [Truthful Calibration Errors for Multi-Class Prediction — Y. Lu, Y. Wu, J. Hartline & L. Hu (2026), NeurIPS 2026](https://arxiv.org/abs/2510.06388) — 10 pages of main text, about 10 pages of appendix, then the NeurIPS checklist. OpenReview page: [q98y9pHu2F](https://openreview.net/forum?id=q98y9pHu2F). Read closely: Section 1 up to Example 1.1 (the one-paragraph reason ECE is not truthful); Section 2 (linear property `Γ_ϕ`, truthfulness, completeness/soundness, fixed vs quantile binning, Definition 2.1); Section 3 (Theorem 3.1, the bias–variance identity that the whole paper rests on, and Definition 3.2 plus the "why the correction is necessary" paragraph); Section 4.2 (Lemma D.1 table of associated losses and Theorem 4.4). Read the proofs of Theorem 3.1 and Theorem 3.3 in Appendix C. They are short, and they are where you see what "truthful" does and does not buy. Example C.1 (confidence aggregation breaks truthfulness) and Example D.2 (classwise + confidence calibrated, yet Blackwell order reversed) are worth working through by hand. Skim Theorem 4.1/4.2 proofs (standard garbling argument). Read Figure 3 and Table 1 (Appendix) slowly, keeping in mind that the y-axes of the truthful errors are divided by `m` and that `m = 2000` bins on `n = 5000` test points means 2.5 points per bin. Table 2 repeats Table 1 on the dominance subset. Code: the checklist says it is in the supplementary material; I found no public repository.

**Further reading:**
- [A Perfectly Truthful Calibration Measure — J. Hartline, L. Hu & Y. Wu (2026), COLT 2026 (arXiv 2025)](https://arxiv.org/abs/2508.13100) — the binary predecessor: averaged two-bin calibration error (ATB) and the variance-additivity recipe, including quantile-binned ℓ2-ECE. This paper lifts that recipe to vector-valued linear properties and adds the confidence correction.
- [Truthfulness of Calibration Measures — N. Haghtalab, M. Qiao, K. Yang & E. Zhao (2024), NeurIPS 2024](https://arxiv.org/abs/2407.13979) — introduces truthfulness as a requirement, in the sequential (online) setting, shows that the standard measures are far from truthful, and gives an approximately truthful measure (SSCE). The batch-setting, exact version here is the counterpart.
- [Revisiting the Calibration of Modern Neural Networks — M. Minderer et al. (2021), NeurIPS 2021](https://arxiv.org/abs/2106.07998) — the empirical study whose observation (ECE rankings flip with the bin count) motivates the experiments. The experimental pipeline (temperature scaling per checkpoint, calibration error vs accuracy plots) is copied from there.
- [Top-label calibration and multiclass-to-binary reductions — C. Gupta & A. Ramdas (2022), ICLR 2022](https://arxiv.org/abs/2107.08353) — the counterpoint on confidence calibration: it argues confidence calibration is hard to interpret because it does not condition on which label is on top, and proposes top-label calibration. The correction term here attacks the same weakness from the incentive side.

**Why this matters** — When you compare two models by ECE you implicitly assume that a lower number means "closer to calibrated". On a finite test set that is false for every standard estimator: a model that reports coarser, pooled probabilities gets more samples per bin, hence less sampling noise, hence lower ECE. The measure therefore rewards *losing information*. The paper asks what a calibration error must look like so that reporting the true conditional distribution minimises its expectation (truthfulness), and finds a minimal change to binned ECE that achieves it for any linear property of the label: square the per-bin summed residual instead of taking its norm. The transferable lesson is a decomposition: the expected truthful error equals a report-dependent squared bias plus `(m/n)` times a proper-loss risk (Brier for classwise). Ranking models by it is therefore ranking them by "calibration bias + sharpness", which explains why the ranking is stable across bin counts, and also why it is not a pure miscalibration number.

**Core ideas**

*The incentive problem (Example 1.1).* `n` samples with true probabilities `p*_i = i/n`. A truthful predictor puts every sample at a different value. If ECE conditions on exact values, each "bin" has one sample and the residual `|p_i − y_i|` is order 1, so ECE is `O(1)`. The constant predictor `1/2` pools everything, its single bin has residual of order `√n`, divided by `n` gives `O(1/√n)`. With `m` bins the truthful predictor pays `O(√(m/n))` and the constant still `O(1/√n)`. Lower ECE for strictly less information. Proper scoring rules do not have this problem, but they are not calibration measures: their expected value does not go to zero for a calibrated predictor (Brier of a calibrated coin is 1/4 forever).

*Setup: linear properties (Sec. 2).* Labels `y ∈ Y = {1..k}`, a fixed feature map `ϕ: Y → R^d`, and the property

```
Γ_ϕ(P) = E_{y~P}[ϕ(y)]  ∈ R_ϕ = conv{ϕ(y)}
predictor g: X → R_ϕ is calibrated for Γ_ϕ  iff  E[ϕ(y) | g(x) = u] = u  for all u
  binary:         ϕ(y) = y,           y ∈ {0,1}
  full multiclass ϕ(y) = e_y          (one-hot; report is the whole probability vector)
  classwise       ϕ_r(y) = 1[y = r]   (k scalar properties, one per class)
```

A batch measure `CAL(u_{1:n}; y_{1:n})` is *truthful* if for any per-sample label distributions `P_i` with `μ*_i = Γ_ϕ(P_i)` and independent `y_i ~ P_i`, `E[CAL(μ*_{1:n}; y)] ≤ E[CAL(u_{1:n}; y)]` for every alternative report. Note the samples need not be identically distributed: truthfulness is a per-batch, distribution-free statement. *Completeness/soundness* are separate, asymptotic: expected error → 0 for calibrated predictors, stays > 0 otherwise.

*Binning.* A binning rule `B` maps the reports (never the outcomes) to `m` bins; `m` is fixed in advance and empty bins count. Fixed bins: equal-width intervals. Quantile bins: sort reports, break ties by sample index, cut into `m` groups of `n/m`. "Consistent regime": `m → ∞` and `n/m → ∞`.

*The construction (Definition 2.1).*

```
LinECE_{ϕ,B}(u; y) = (1/n)    Σ_{bins B} ‖ Σ_{i∈B} (u_i − ϕ(y_i)) ‖_1          (standard ECE-type, ℓ1)
LinCE_{ϕ,B}(u; y)  = (m/n²)   Σ_{bins B} ‖ Σ_{i∈B} (u_i − ϕ(y_i)) ‖_2²         (the truthful one)
```

The prefactor `m/n²` does not depend on the reports, so it changes nothing about truthfulness. It is chosen so that, with `n/m` samples per bin, the bias part converges to the usual squared calibration error.

*Why squaring works (Theorem 3.1).* Write `ξ_i = ϕ(y_i) − μ*_i` (mean zero, independent). Because bins depend only on reports, conditioning on the reports fixes the partition, and per bin

```
Σ_{i∈B} (u_i − ϕ(y_i)) = Σ_{i∈B} (u_i − μ*_i) − Σ_{i∈B} ξ_i
E‖·‖² = ‖Σ_{i∈B}(u_i − μ*_i)‖²  +  Σ_{i∈B} E‖ξ_i‖²          (cross terms vanish: mean zero, independence)

E[LinCE] = (m/n²) Σ_B ‖Σ_{i∈B}(u_i − μ*_i)‖²   +   (m/n²) Σ_i E‖ϕ(y_i) − μ*_i‖²
           \_____ report-dependent bias ______/       \__ report-independent variance __/
```

The variance term is the same whatever you report, so the only thing the predictor controls is the bias term, which is ≥ 0 and is 0 at `u_i = μ*_i`. That is the whole proof. The ℓ1 version has no such split: `E|bias − noise|` depends on how much noise is pooled, which is exactly what pooling exploits. In the scalar case with quantile binning and `m/n → 0, m → ∞`, `E[LinCE] → E[(h(x) − E[ϕ(y)|h(x)])²]`, the population squared calibration error. The proof approximates the residual function by a step function with `K` pieces and notes that sorted quantile bins straddle at most `K−1` of its jumps.

Three things I would flag that the paper does not dwell on (my reading):
- *Weak, not strict, truthfulness.* The bias term only sees the *per-bin sum* of `u_i − μ*_i`. Any report whose errors cancel inside every bin ties with the truth. The constant `1/2` in Example 1.1 with fixed bins is such a report (see the toy example: it ties to six decimals). LinCE does not reward pooling, but it does not punish it either. Hartline et al.'s ATB is stated as strictly truthful; this construction is not.
- *At finite n it is a scaled proper score, not a distance to calibration.* For a calibrated predictor the expectation is `(m/n)·E[loss]` (Lemma D.1), e.g. `(m/n)·Brier/k` for classwise. With `m = 2000, n = 5000` that factor is 0.4, so the measured "calibration error" of a calibrated model is dominated by its Brier score. Completeness only holds as `m/n → 0`.
- *Quantile binning of tied reports depends on the sample index.* Ties are broken by index. If the data order correlates with the truth, a constant report is sliced into informative bins and looks badly miscalibrated (toy example: 0.084 vs 0.0017). This is outcome-independent, so truthfulness still holds, but the number is sensitive to the order of the test set.

*Classwise and full multiclass.* Classwise: average the scalar LinCE over the `k` one-vs-rest coordinates, each binned separately with the same `m`. Truthful by Theorem 3.1 applied per coordinate. Full multiclass: `ϕ(y) = e_y` with a binning rule on the probability vector. Covered by the theorem, but the experiments only use the classwise version. (Binning a `k = 100`-dimensional vector is not discussed; the completeness limit is only proved for `d = 1`.)

*Confidence calibration needs a correction (Sec. 3.2).* Confidence evaluation picks `r_i = argmax_r p_i^(r)`, `c_i = p_i^(r_i)`, `z_i = 1[y_i = r_i]` and runs a binary error on `(c_i, z_i)`. The report now also chooses *which* binary problem is evaluated, so truthfulness of the binary error is not enough. With `q_i` the true probability of the chosen label, the expected squared binary error has variance `Σ q_i(1 − q_i)`, which is *smaller* for labels with `q_i` near 0 than near 1/2. Choosing an unlikely label as "top" lowers the noise. Example C.1: true posterior `(1/2, 1/k, 1/2 − 1/k)`; reporting the uniform distribution makes tie-breaking select the `1/k` class and gives expected error `(m/n)(1/k)(1−1/k) < m/(4n)`. Fix:

```
ConfCE^corr_B(p; y) = (m/n²) Σ_B ( Σ_{i∈B} (c_i − z_i) )²   +   (m/n)·(1 − (1/n) Σ_i z_i)
                                                                \_ m/n × classification error _/
(n²/m)·E[ConfCE^corr | p] = Σ_B (Σ_{i∈B}(c_i − q_i))²  +  Σ_i (1 − q_i²)
```

`1 − q²` is decreasing in `q`, so the best choice of top label is the truly most likely one and the best confidence is its true probability. The correction is at most `m/n`, so it disappears in the consistent regime and completeness/soundness are inherited from the scalar case. The associated loss is `ℓ_conf(p, y) = 1 − z + (c − z)²` (0-1 loss plus squared confidence loss), which the appendix checks is proper.

*Decision-theoretic results (Sec. 4).* Blackwell dominance `f ⪰_B g`: `g(x)` can be simulated from `f(x)` by a garbling independent of `y`; equivalently every downstream decision maker does at least as well seeing `f`.
- *Theorem 4.1.* Any truthful measure respects Blackwell dominance among calibrated predictors: `E[CAL(f)] ≤ E[CAL(g)]`. Proof: conditioned on `f(x_{1:n})` and the garbled `g̃`, `f` is the truthful report and `g̃` an alternative. This is generic (it uses only truthfulness), and it is the formal version of "truthful measures do not reward throwing away information". For the multiclass measures it needs *full* calibration.
- *Theorem 4.2.* Canonical recalibration `h̄(x) = E[ϕ(y)|h(x)]` never increases the expected truthful error. Same argument.
- *Lemma D.1 / Theorem 4.3.* Under the weaker notions you get exact identities: classwise-calibrated `h` has `E[LinCE^cw] = (m/n)·E[Brier]/k`; confidence-calibrated `h` has `E[ConfCE^corr] = (m/n)·E[ℓ_conf]`. So among weakly calibrated predictors these errors order models by those specific proper losses, not by all decision problems. Example D.2 shows a predictor that is classwise and confidence calibrated, Blackwell-dominates a fully calibrated one, and still gets a larger error (`4m/27n` vs 0). Weak calibration is not enough for the Blackwell statement.
- *Theorem 4.4 (approximate).* Write `(n/m)E[CAL(h)] = E[ℓ_CAL(h̄(x), y)] + ρ_CAL(h)` with residual `ρ ≥ 0`. If `ρ(f) ≤ ε` and `f̄` beats `ḡ` on the associated loss by at least `ε`, the ranking `E[CAL(f)] ≤ E[CAL(g)]` holds. The proof is a two-line subtraction. Note that `ρ` is measured against the *full* posterior given the whole probability vector, so for classwise/confidence errors it can be large even for weakly calibrated models (Example D.2: `ρ_cw = 4/27`). The experiments do not estimate `ρ` and do not verify this condition; the paper says so explicitly in Sec. 5.

*Experiments (Sec. 5, App. E–F).* CIFAR-100; the 10k official test split is split 5k validation (only for temperature scaling) / 5k test (all numbers). Nine timm ImageNet-pretrained models (MobileNetV3-Small 0.5/0.75/1.0, ResNet-10t/18/34/50/101/152), fine-tuned 100 epochs, SGD lr 1e-3, momentum 0.9, wd 5e-4, cosine schedule, batch 256, 224×224 inputs. Every epoch checkpoint is a predictor, temperature-scaled by validation cross-entropy (L-BFGS). Within-model pool: 40 MobileNetV3-Small-1.0 traces on training subsets 2.5 %–100 %. Cross-model pool: 9 architectures × 5 traces (20/40/60/80/100 %). Bin counts 5, 20, 2000. Compared: ConfECE (ℓ1, fixed bins), ConfCE (squared, uncorrected), ConfCE^corr and LinCE^cw (quantile).

Results (Table 1, Spearman, within-model / cross-model):
- *Correlation with classification error.* ConfECE(fix,5): −0.277 / 0.604; ConfECE(fix,20): −0.009 / 0.654; ConfCE(qua,5): −0.121 / 0.582. Truthful: ConfCE^corr(qua,5): 0.272 / 0.753, (qua,20): 0.691 / 0.891; LinCE^cw(qua,5): 0.884 / 0.873, (qua,20): 0.887 / 0.875. At 2000 bins every measure correlates ≥ 0.966 with classification error.
- *Agreement across bin counts.* ConfECE 2k vs 5: −0.285 / 0.624. ConfCE^corr 2k vs 5: 0.272 / 0.760. LinCE^cw 2k vs 5: 0.895 / 0.907, 20 vs 5: 0.997 / 0.997.
- Figure 3: the non-truthful confidence errors turn upward late in training at 5 and 20 bins (better models look less calibrated); the truthful ones stay monotone.

Caveats on the experiments:
- *The headline robustness is mostly LinCE^cw.* ConfCE^corr is better than the uncorrected versions but its within-model agreement between 2000 and 5 bins is only 0.272. The abstract's claim ("our truthful classwise error gives more stable rankings") is accurately worded; the intro's broader "our truthful calibration errors preserve the same qualitative ordering" is stronger than the confidence numbers support.
- *Why it is stable (my interpretation).* After temperature scaling the models are close to calibrated, so by Lemma D.1 `E[LinCE^cw] ≈ (m/n)·Brier/k + small bias`. A quantity proportional to the Brier score will of course correlate with classification error and agree with itself across `m` (the factor `m` cancels in a rank). The experiment therefore confirms the identity more than it shows that the measure detects miscalibration well. A test with deliberately miscalibrated predictors (no temperature scaling, or mis-tuned temperatures) at equal accuracy would separate the two; it is not run. The authors list this regime as a limitation (Appendix A).
- *2000 bins on 5000 points* is 2.5 samples per bin; at that resolution all measures are dominated by the variance term, which explains the ≥ 0.97 correlations with accuracy.
- Figure 1/3(a) uses fixed bins for ConfECE while the truthful errors use quantile bins; the text says the trends are similar and defers fixed-bin results to the appendix.
- The `±` in the tables is "1.96 standard deviations"; the source of variability (bootstrap over test points? over checkpoints?) is not stated.
- One dataset, one post-hoc method (temperature scaling), only image classifiers. Full multiclass `LinCE` with `ϕ = e_y` is never evaluated.
- The "maximum dominance set" (Figure 2) is a longest chain in the empirical dominance DAG over five losses (classification error, cross-entropy, Brier, spherical, confidence loss). Five losses is far from Blackwell dominance, as the paper notes.

**A small example**

Computed with a short NumPy script (exact expectations from the Theorem 3.1 identity, ECE by 20 000 Monte Carlo draws).

*Part 1: pooling (Example 1.1), binary, `n = 1000`, `p*_i = i/1000`, `m = 10` bins.*

```
report                     bins      E[ECE]   E[LinCE] = bias + variance
truthful p*_i              fixed     0.0315   0.000000 + 0.001667 = 0.001667
constant 0.5               fixed     0.0103   0.000002 + 0.001667 = 0.001669
shrunk 0.5+0.5(p*−0.5)     fixed     0.1259   0.030125 + 0.001667 = 0.031792
truthful p*_i              quantile  0.0313   0.000000 + 0.001667 = 0.001667
constant 0.5               quantile  0.2517   0.082500 + 0.001667 = 0.084167
shrunk                     quantile  0.1295   0.020625 + 0.001667 = 0.022292
```

Read it as follows. With fixed bins, ECE ranks the uninformative constant three times better than the truth (0.0103 vs 0.0315). LinCE has the same variance term (`(m/n²)Σ p*(1−p*) = 0.001667`) for every report. The constant's bias is tiny because `Σ_i(0.5 − i/n) = −0.5`, so it *ties* with the truth: the measure is truthful, not strictly truthful. A report that is wrong in a way that does not cancel within bins (shrinkage) is penalised by the bias term. With quantile bins, ties among the constant reports are broken by sample index, here aligned with `p*`, so the constant is cut into 10 informative bins and gets a large bias. This is legitimate under the definition but shows that the number depends on the test-set order for tied reports.

*Part 2: why confidence needs the correction (Example C.1), `k = 3`, true posterior `(1/2, 1/3, 1/6)`, `n = 1000`, `m = 10`, uniform report's tie-break picks the 1/3 class.*

```
                       q (true prob. of chosen top label)   uncorrected     corrected
truthful (c = 1/2)     1/2                                   0.00250         0.00750
uniform  (c = 1/3)     1/3                                   0.00222         0.00889
```

Both reports have zero bias (confidence equals the true probability of the chosen label), so only the variance term differs. Uncorrected: `(m/n)·q(1−q)`, which is 0.25·0.01 for the truth but 0.222·0.01 for the uniform report, so lying wins. Corrected: `(m/n)·(1 − q²)` = 0.0075 vs 0.00889, so the truth wins. Monte Carlo agrees to within 0.00003 in all four cells.

**How it connects**

- [Fit-on-the-test view (Kängsepp et al., 2025)](2025-kangsepp-fit-on-the-test.md) treats the bin count as a model-selection problem solved by cross-validation on the test set. This paper sidesteps choosing `m` by making the *ranking* insensitive to it. The two views are complementary: the fit-on-the-test view cares about the value of the error (estimating `CE`), this one about the incentive and the ranking. For the calibration taxonomy, they are two different axes, estimation quality vs incentive compatibility.
- [Grouping loss (Perez-Lebel et al., 2023)](2023-perez-lebel-grouping-loss.md): Brier = calibration loss + grouping loss + irreducible loss. Here, for a calibrated predictor, `E[LinCE^cw] = (m/n)·Brier/k`. The "variance" part of the truthful error is therefore the grouping plus irreducible part of the Brier score, scaled by `m/n`. Placing both decompositions side by side makes clear what the truthful error measures at finite `n`.
- *Calibration taxonomy paper (TMLR).* Truthfulness is a clean, checkable property for a taxonomy of calibration measures, next to completeness, soundness, continuity and estimability. The linear-property framing (`Γ_ϕ = E[ϕ(y)]`) is a natural organising axis: binary, classwise, full multiclass and moment calibration are all instances, while confidence/top-label calibration is *not* linear, because the report picks the evaluated coordinate. That is a precise reason why confidence-type notions behave differently.
- *MuZero.* The value and reward heads with a categorical support and two-hot targets predict `E[support-projection(return)]`, which is a linear property with `ϕ(y)` = two-hot vector. Calibration of the expected value along the support is then checkable with `LinCE_{ϕ,B}`, and Theorem 4.2 says recalibrating the value head cannot raise it. The policy head is a multiclass distribution over actions, but its targets are MCTS visit counts, not sampled labels, so the i.i.d. outcome model behind truthfulness does not apply directly (my inference).
- *Power grid topology control (Grid2Op/L2RPN, PPtopogym).* A binary predictor of "overload / game over within H steps" used to gate expensive simulation or MCTS is exactly the binary case. If several such predictors are compared on one validation set of episodes, ranking them with squared quantile-binned error instead of ECE avoids preferring a predictor that just outputs the base rate. The finite-`n` term then behaves like `(m/n)·Brier`, which is what matters for a gating decision anyway.
- None obvious for RL theory beyond the Blackwell/garbling argument, which is the same as the value-of-information order used in comparing observation models.

**Check yourself**

1. Why does replacing the ℓ1 norm of the per-bin summed residual by its squared ℓ2 norm make the error truthful, and why does the argument need the binning rule to be outcome-independent?
2. In the confidence setting both reports in Example C.1 are "calibrated" for the label they select. What exactly makes the uncorrected squared error prefer the uniform report, and why does adding `(m/n)·classification error` fix it?
3. Ranking temperature-scaled checkpoints by `LinCE^cw` gives Spearman ≈ 0.99 with classification error at 2000 bins. Is this evidence that `LinCE^cw` measures miscalibration well? What experiment would distinguish the two readings?

<details><summary>Answers</summary>

1. Conditioning on the reports fixes the bins. The summed residual splits into a deterministic bias part and a sum of independent mean-zero noise terms. Squaring and taking expectations kills the cross term, so the expected error is (bias)² plus a noise variance that does not depend on the report. The report only affects the non-negative bias, which is zero at the truth. With the ℓ1 norm, `E|bias + noise|` depends on the noise level, which the predictor can lower by pooling samples into fewer, larger bins. If the bins depended on the outcomes, conditioning on the reports would not fix the partition and the noise terms would no longer be independent of the bin assignment, so the cross term would not vanish.
2. With zero bias, the expected squared error is `(m/n²)Σ q_i(1−q_i)`, the Bernoulli variance of the "correct" indicator. That is maximal at `q = 1/2` and smaller for less likely labels, so selecting a less likely class as "top" reduces noise. The correction adds `(m/n²)Σ(1 − q_i)`, giving `(m/n²)Σ(1 − q_i²)`. That is strictly decreasing in `q`, so the most likely label is the optimal choice, and given the label the bias term forces the confidence to equal `q`.
3. No, not by itself. For a calibrated predictor `E[LinCE^cw] = (m/n)·Brier/k`, and at 2.5 samples per bin the variance term dominates, so the measure is essentially a scaled Brier score, which tracks classification error. The high correlation is what the identity predicts for near-calibrated models. To show that it detects miscalibration you would hold accuracy fixed and vary calibration, e.g. evaluate each checkpoint at several deliberately wrong temperatures, and check that the error increases with the distance from the optimal temperature, consistently across bin counts.

</details>
