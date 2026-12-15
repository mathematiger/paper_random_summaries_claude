---
title: "Evaluating Epistemic Uncertainty: Beyond OOD Detection and Active Learning"
authors: ["Jakub Paplhám", "Willem Waegeman", "Eyke Hüllermeier", "Vojtěch Franc"]
year: 2026
venue: "NeurIPS 2026, Track on Evaluations and Datasets"
link: "https://arxiv.org/abs/2607.14817"
added: 2026-12-16
category: "machine-learning/uncertainty-estimation"
tags: ["epistemic", "aleatoric", "regret", "reject-option", "selective-prediction", "ood-detection", "active-learning", "benchmark", "repeated-labels", "cifar-10h", "pareto-gap", "evaluation"]
---

# Evaluating Epistemic Uncertainty — OOD detection, active learning and "reject where the model is wrong" are three different optimisation problems with three different optimal scores, so they rank uncertainty methods differently; say which decision your epistemic estimate serves

**Main reference:** [Evaluating Epistemic Uncertainty: Beyond OOD Detection and Active Learning — J. Paplhám, W. Waegeman, E. Hüllermeier & V. Franc (2026), NeurIPS 2026 (Evaluations and Datasets track)](https://arxiv.org/abs/2607.14817) — CTU Prague / Ghent / LMU Munich; 10 pages main text plus appendices A–G. Read closely: Section 3 (realized vs expected components, eqs. 2–3, and selector coverage/risk/regret, eqs. 4–6; everything else is built on these), Section 4 in full (one subsection per task with its optimal score; Table 1 is the summary; Theorem 1 and the Pareto gap in 4.2), and Section 5's last three paragraphs (AL by true regret, selective vs regret, Pareto gap). Read Figure 1 slowly: panel (a) is the rank of each of 14 methods under each task metric, panel (b) the Spearman correlation between task rankings, with seed-to-seed agreement on the hatched diagonal. Read Table 2 with its caption next to it: pairs of numbers are either near/far OOD sets or "trained on annotator distributions / one label". Figure 2 (1-D sandbox, five objectives pick five different 20 % subsets) is the best single picture of the argument. Skim Related Work. Appendix A has the loss-specific closed forms of `A*` and `E*`, C the KKT algebra behind Theorem 1, D the Pareto-gap computation, E the methods and training protocols, F–G per-dataset tables. Code (as given in Appendix E): [paplhjak/neurips2026-evaluating-epistemic-uncertainty](https://github.com/paplhjak/neurips2026-evaluating-epistemic-uncertainty); methods come from the `probly` library.

**Further reading:**
- [Epistemic Reject Option Prediction — V. Franc & J. Paplhám (2025), arXiv preprint](https://arxiv.org/abs/2511.04855) — the direct predecessor: defines the predictor that abstains when the conditional regret exceeds a rejection cost and shows that under log loss the epistemic term is the optimal score for it. This paper turns that into an evaluation protocol and embeds it with Chow's rule into one family.
- [Benchmarking Uncertainty Disentanglement: Specialized Uncertainties for Specialized Tasks — B. Mucsányi, M. Kirchhof & S. J. Oh (2024), NeurIPS D&B](https://arxiv.org/abs/2402.19460) — the large benchmark this paper extends and partly contradicts: it judges disentanglement by the rank correlation of the aleatoric and epistemic estimates; here that criterion is argued to be invalid when the true components are themselves correlated.
- [Uncertainty Quantification with Proper Scoring Rules: Adjusting Measures to Prediction Tasks — P. Hofman, Y. Sale & E. Hüllermeier (2025), arXiv preprint](https://arxiv.org/abs/2505.22538) — the scoring-rule family of total/aleatoric/epistemic measures (log, Brier, 0/1 variants) that matches this paper's per-loss components; same "the task decides the measure" message, from the measure side rather than the evaluation side.

**Why this matters** — Nearly every epistemic-uncertainty paper validates its estimator on OOD detection and active learning, sometimes on selective prediction, and treats a good score there as evidence that the method "knows what it does not know". This paper asks the obvious but rarely checked question: are these tasks even solved by the same score? Writing each task as a decision problem shows they are not: OOD detection is solved by an input-density ratio, active learning by expected error reduction of a *retrained* model, selective prediction by the total risk, and only the epistemic reject option by the regret, which is what mutual information or predictive variance actually estimate. On datasets with ~50 human labels per image the regret is observable, and the rankings of 14 standard methods disagree accordingly. The transferable lesson: an uncertainty estimate is only good *for a decision*, and the evaluation metric must be the metric of that decision.

**Core ideas**

*Setting and the two kinds of components.* Data follow `p(x, y | θ) = p(x) p(y | x, θ)` with unknown true `θ*`, `p*(y | x) = p(y | x, θ*)`, and a loss `ℓ(ŷ, y)`. Two predictors:

```
h(x, θ)  = argmin_ŷ E_{y ~ p(y|x,θ)} ℓ(ŷ, y)        Bayes-optimal predictor if θ were known
H(x, D)  = argmin_ŷ E_{y ~ q(y|x)}   ℓ(ŷ, y)        the learned model's prediction from its predictive q
```

Realized components (what actually happens under the one true `θ*`, eq. 2):

```
T*(x, D) = E_{y~p*}[ ℓ(H(x,D), y) ]       total risk of the model at x
A*(x)    = E_{y~p*}[ ℓ(h(x,θ*), y) ]      Bayes risk = aleatoric
E*(x, D) = T* − A*                         regret = reducible error = "epistemic"
```

Expected components (what a learner can compute, averaging over its posterior `(θ, y) ~ p(θ, y | x, D)`, eq. 3): `T̄ = E[ℓ(H, y)]`, `Ā = E[ℓ(h(x,θ), y)]`, `Ē = T̄ − Ā`. The key identity: for a Bayesian predictor, `Ē` under log loss *is* the mutual information `I(y; θ | x, D)` (BALD), and under squared loss it *is* the posterior variance of the predictive mean. So the standard epistemic scores are posterior estimates of the realized regret `E*`, and the honest way to evaluate them is how well they identify `E*`. Closed forms (Appendix A): log loss `A* = H(p*)`, `E* = KL(p* ‖ q)`; Brier `A* = 1 − ‖p*‖²`, `E* = ‖q − p*‖²`; 0/1 `E* = p*(y*) − p*(ŷ)`; squared `E* = (μ_q − μ_p)²`.

*Selectors and the two classical tasks.* A selector `C(x) ∈ [0, 1]` accepts inputs; over `x ~ p*(x)`:

```
ρ(C)  = E[C(x)]                         coverage
Ri(C) = E[C(x) T*(x)] / ρ(C)            selective risk
Re(C) = E[C(x) E*(x)] / ρ(C)            selective regret
```

Selective prediction minimizes `Ri` and is solved by thresholding `T*` (Chow 1970); the regret task minimizes `Re` and is solved by thresholding `E*` (Franc & Paplhám 2025). A score `s` gives one selector per coverage `κ` (accept the fraction `κ` with the lowest `s`), and the metrics are the areas `AuRC(s) = ∫₀¹ Ri(C_κ^s) dκ` and `AuReC(s) = ∫₀¹ Re(C_κ^s) dκ`, normalized as

```
n-AuReC(s) = (AuReC(s) − AuReC_oracle) / (AuReC_random − AuReC_oracle)      oracle orders by E*, random by a random ordering
```

so 0 = optimal ordering, 1 = random (and values above 1 are possible). Why the normalization: each method has its own predictor `H`, hence its own `E*`; the raw area mixes "how good are the predictions" with "how good is the ordering". The normalized area isolates the ordering. Caveat (from Appendix F as I could read it): this matters a lot in practice. Evidential networks are ranked first on normalized log-loss regret on CIFAR-10H, yet second-worst on the raw area and 12th on accuracy, so "best epistemic estimator" here means "best at sorting its own errors", not "has small errors".

*Theorem 1: one family between Chow and the epistemic reject option.* The joint problem

```
(P_ρ)   max_C ρ(C)   s.t.   Ri(C) ≤ r,   Re(C) ≤ γ
```

(and the two companion problems that minimise risk or regret at fixed coverage) has, under finiteness and a continuity assumption that rules out threshold ties, optimal selectors of the form

```
C*(x) = 1{ (1 − λ) A*(x) + λ E*(x) ≤ τ },      λ ∈ [1/2, 1]
```

`λ = 1/2` gives `T*/2`, i.e. Chow's total-risk rule; `λ = 1` gives pure regret. The proof is KKT on the Lagrangian: the risk constraint contributes `A* + E*` with multiplier `ν_r`, the regret constraint `E*` with multiplier `ν_γ`, and the combined weight is `λ = (ν_r + ν_γ)/(2ν_r + ν_γ)` (Appendix C), which is automatically in `[1/2, 1]` because the multipliers are non-negative. Why it matters: aleatoric uncertainty can never get *more* weight than epistemic in any of these tasks, and the endpoints are the two tasks people already use. Every λ in between is a legitimate "use case" that needs both components.

*The Pareto gap.* Sweeping `λ` and `τ` traces the Pareto surface `S*` of (coverage, risk, regret). A method with estimates `(Â, Ê)` can only reach selectors `1{w₁Â + w₂Ê ≤ τ}`. The gap is a modified inverted generational distance (IGD⁺) from `S*` to the method's attainable points, with coverage replaced by `1 − ρ`, risk and regret divided by their full-coverage values, and the whole thing divided by the gap of a random ordering, so 0 = optimal and 1 = random. `S*` uses 51 values of `λ`; the method's surface uses 361 angles of `(w₁, w₂)`. Why this replaces rank correlation between `Â` and `Ê` (the Mucsányi et al. criterion): the true `A*` and `E*` can be strongly correlated themselves (0.87 on CIFAR-10H), e.g. when the model errs mostly on ambiguous images; a high correlation of the estimates then reflects the data, not a failure to disentangle. Caveat stated by the authors: thresholds and weights are chosen on the test set, so it is an oracle measure of the decomposition's potential, not a deployable result.

*OOD detection is a different problem.* With in-distribution density `p_id(x)` and OOD density `p_ood(x)`, both the Neyman–Pearson and the cost formulations are solved by thresholding `p_ood(x)/p_id(x)`; AUROC and FPR@95 depend only on the ROC curve, so the likelihood ratio is optimal for them too. This score involves neither the loss nor `p*(y | x)`. A supervised model's epistemic uncertainty goes to zero with more data; the density ratio does not. So "good OOD AUROC" certifies density modelling, not regret estimation.

*Active learning is a different problem.* Two formulations. Final loss: choose the labels that minimize the expected risk of the retrained model; for one label at a time this is expected error reduction,

```
s_EER(x) = E_{y ~ p*(·|x)} E_{x' ~ p*} [ E*(x', D) − E*(x', D ∪ {(x, y)}) ]
```

a global quantity (how one label at `x` changes regret everywhere after retraining), not the local regret at `x`. An input with large `E*(x)` but negligible test density can have EER ≈ 0, and vice versa. Information formulation: BALD, `s = I(y; θ | x, D)`, which equals the expected log-loss regret pointwise, but only for log loss. The metric (normalized area under the accuracy–budget curve, NAUC) scores the final-loss formulation. Section 5 makes this concrete: on DCIC and APPA-REAL, acquiring by the *true* regret of the current model is worse than standard scores such as predictive entropy and on DCIC is at or below random (Table 2, last column: DCIC median −0.2 % / −4.0 %, APPA-REAL +2.8 / +7.5). Appendix analysis: NAUC correlates with the models' mean regret (0.76 log, 0.98 Brier) but only 0.17 with how well their epistemic estimate orders the regret. In other words AL rewards methods that learn fast, not methods that estimate regret well.

*The 1-D sandbox (Fig. 2).* Ridge regression on 100 RBF bases, a Rossellini-type target `y = sin(0.2/(x + 0.16)³) + ε` with noise variance growing in `x`, and a training density with a well around `x ≈ 0.4`. Region A: fast oscillation, little noise (the predictor is wrong); B: sparse training data (OOD); C: large noise. The 20 % rejected/selected by each optimal score: risk picks C, regret picks A, OOD picks B, and the two AL objectives pick yet other points. Everything is known in closed form, so the disagreement is structural, not estimation noise.

*Experiments.* Datasets with repeated labels, whose empirical annotator distribution is used as `p*(y | x)`: CIFAR-10H (~50 labels for each of the 10,000 CIFAR-10 test images; near-OOD CIFAR-100, far-OOD from OpenOOD v1.5), the eight DCIC datasets (microscopy, plankton, tree species, …; OOD = the other DCIC test sets), and APPA-REAL (apparent-age votes treated as a distribution over integer ages; near-OOD = LAION-Face detections that are drawings, dolls or animals; far-OOD ImageNet/Places365). 14 methods from `probly`: MC-Dropout (p = 0.1, 0.5), DropConnect, last-layer Laplace, SWAG, MFVI-BNN, Deep Ensemble (5 members), BatchEnsemble, SubEnsemble, SNGP, DDU, Evidential, PostNet, NatPN; sampling methods use 20 samples, Dirichlet methods use `K/α₀` as epistemic score. Backbones: ResNet-18 from scratch on CIFAR-10 (200 epochs, SGD lr 0.1, cosine), ImageNet-pretrained ResNet-18 on DCIC (AdamW), a small head on frozen ResNet-101 age features for APPA-REAL. Losses: log, Brier, 0/1; absolute loss for age. Three seeds (five on APPA-REAL). What I did not find: which epistemic score each non-Dirichlet method uses in detail (presumably the loss-specific `Ē`, i.e. MI for log loss; my inference), and how the 50-label empirical distribution's own estimation noise is handled (no bias correction is mentioned).

*Results.*

- **Rank agreement (Fig. 1, Table 2, Spearman over 14 methods).** CIFAR-10H: regret–OOD 0.18 (near) / 0.04 (far), regret–AL 0.18, OOD–AL 0.34 / 0.35. DCIC median: regret–OOD 0.21, regret–AL −0.06, OOD–AL −0.21. APPA-REAL: regret–OOD 0.64 / 0.47, regret–AL −0.08. Under Brier and 0/1 loss on CIFAR-10H regret–OOD rises only to 0.22–0.53, regret–AL is 0.24 and 0.05. Near and far OOD agree with each other (0.92, 0.74), and the regret ranking is stable across seeds (0.93 on CIFAR-10H; three DCIC datasets are unstable and excluded from medians).
- **Concrete inversions (Fig. 1a, CIFAR-10H).** DDU is 2nd/1st on near/far OOD and 1st on 0/1 regret, but 13th of 14 on active learning. Deep Ensemble is 1st on AL and near-OOD but 8th on log-loss regret. Evidential is 1st on selective prediction and regret under log loss but 13th on Brier regret. NatPN is last nearly everywhere (near-OOD AUROC 0.256, below chance).
- **Selective prediction ≈ regret task, but only because of the data.** Regret–risk ranking agreement is 0.96 (CIFAR-10H), 0.92 (APPA-REAL), 0.81 (DCIC median), because on these datasets `T*` and `E*` order the inputs similarly (models trained on single labels have a large regret share). Training on the annotator distributions pushes the model toward `p*`, the regret share drops from 0.59 to 0.37 (median), the risk–regret correlation from 0.95 to 0.76, and on Treeversity#6 the two task rankings decouple (0.25) while the regret ranking stays seed-stable (0.82).
- **Disentanglement barely helps.** On the two datasets where risk and regret clearly differ (Pig, Treeversity#6), the best weighted sum of a method's `Â` and `Ê` reduces its Pareto gap by only 4 % and 9 % relative to the best single estimate, and the gaps stay at 0.40 and 0.28 (0 optimal, 1 random).

*Caveats beyond the authors' own.* (i) The "regret" is measured against the annotator distribution, i.e. human label noise plays the role of `p*`; with ~50 votes the empirical distribution is itself noisy, which biases `E*` upward for sharp predictors under log loss (KL is sensitive to small probabilities; my inference, not analysed in the paper); the paper calls the quantity "operational" and mixes approximation, optimization and estimation error into it. (ii) Rankings over 14 methods with 3 seeds give Spearman values with wide confidence intervals; differences like 0.18 vs 0.04 should not be over-read. (iii) Normalized areas compare orderings, not error levels; a deployer cares about both. (iv) One architecture per dataset. (v) The OOD argument assumes the standard benchmark formulation; for selective classification with OOD inputs (where OOD inputs count as errors) the optimal score couples the density ratio with the classifier's risk, as the authors note.

*Stated limitations.* Regret needs `p*`, so the regret task and the whole family only run on repeated-label data; the reference is the empirical annotator distribution; the Pareto gap is an oracle (test-set) evaluation; one architecture per dataset, few seeds.

**A small example**

Six inputs, three classes, a two-member ensemble with mean `q`, log loss. True `p*`, members, and the components from a short script (`A* = H(p*)`, `E* = KL(p* ‖ q)`, MI = `H(q) − mean member entropy`):

```
input                 p*                 members                       A*     E*     T*     MI
x1 easy               (.98,.01,.01)      ≈ p*                          0.112  0.004  0.116  0.001
x2 noisy              (.40,.35,.25)      ≈ p*                          1.081  0.000  1.081  0.001
x3 confidently wrong  (.90,.05,.05)      (.10,.85,.05),(.12,.83,.05)   0.394  1.751  2.145  0.001
x4 disagree, mean ok  (.48,.48,.04)      (.90,.06,.04),(.06,.90,.04)   0.833  0.000  0.833  0.441
x5 disagree, mean bad (.90,.05,.05)      (.60,.35,.05),(.20,.75,.05)   0.394  0.610  1.004  0.090
x6 mixed              (.60,.30,.10)      (.40,.50,.10),(.45,.45,.10)   0.898  0.069  0.967  0.001
```

Accept half of the inputs (coverage 0.5) with different scores; risk and regret are averages over the accepted set:

```
score                        accepted        risk    regret
λ = 1/2  (true T*, Chow)     x1, x4, x6      0.639   0.024
λ = 3/4 or λ = 1 (true E*)   x1, x2, x4      0.677   0.001
MI (the epistemic estimate)  x1, x2, x3      1.114   0.585
```

Theorem 1 in miniature: the two oracle endpoints are different Pareto points (lower risk vs lower regret), and an intermediate `λ` lands on one of them here because there are only six inputs. The MI ordering fails in both senses because of `x3`: a confidently wrong, agreeing ensemble has near-zero MI but the largest regret, and `x4` has large MI but zero regret because disagreement averages out to the right answer. n-AuReC (coverage steps 1/6, …, 1): oracle area 0.094, random 0.406, MI area 0.760, so n-AuReC(MI) = 2.14, worse than random; the true total `T*` scores 0.097, almost optimal, because in this toy the regret dominates the risk on the inputs where it is large. That is the paper's selective-vs-regret observation in small: when regret dominates, a total-risk ordering is nearly a regret ordering.

**How it connects**

- [`machine-learning/uncertainty-estimation/2020-loquercio-uncertainty-framework.md`](2020-loquercio-uncertainty-framework.md) — Loquercio et al. validate their epistemic/aleatoric split partly through OOD-style behaviour; this paper says that is evidence about density modelling, and the variance term is the expected squared-loss regret, which should be evaluated against realized regret.
- [`machine-learning/uncertainty-estimation/2026-braun-epicl.md`](2026-braun-epicl.md) — EpICL's Bayes-risk estimator (`A(n)` from the aleatoric part) and its IVR active learning are exactly the two ends discussed here: an `A*` estimate checked against a known irreducible MSE, and an acquisition score that is EER-like (variance reduction at test inputs), not local regret. EpICL's semi-synthetic Bayes-risk check is a regression analogue of using repeated labels as `p*`.
- [`machine-learning/calibration/2023-perez-lebel-grouping-loss.md`](../calibration/2023-perez-lebel-grouping-loss.md) — under log loss `E*(x) = KL(p*(·|x) ‖ q(·|x))`, and its average over `x` is precisely calibration loss plus grouping loss. The regret task asks an uncertainty score to *locate* that divergence pointwise, which is harder than measuring it on average; Perez-Lebel's estimator needs the same `p*` information this paper gets from repeated labels.
- [`machine-learning/calibration/2025-kangsepp-fit-on-the-test.md`](../calibration/2025-kangsepp-fit-on-the-test.md) — same evaluation theme: a metric is only meaningful relative to the estimand, and normalization choices (here oracle/random areas) change which method "wins".
- [`statistics/conformal-prediction/2024-angelopoulos-conformal-foundations.md`](../../statistics/conformal-prediction/2024-angelopoulos-conformal-foundations.md) — conformal selective prediction controls the *risk* of accepted inputs (the `λ = 1/2` end) with finite-sample guarantees; controlling selective *regret* would need a calibration set with `p*`, i.e. repeated labels.
- [OPF literature: sources of uncertainty beyond aleatoric/epistemic](https://github.com/mathematiger/opf_uncertainty_gnn_claude_literature/blob/main/tracks/09-uncertainty-quantification/2026-10-11-X006-sources-of-uncertainty-beyond-aleatoric-epistemic.md) — that entry questions the two-way split itself; this paper's "operational epistemic uncertainty" (approximation + optimization + estimation error lumped into regret) is a concrete case of that critique.
- **MuZero / model-based RL (my inference):** the paper's taxonomy maps directly onto three uses of uncertainty in MuZero. Exploration (which node to expand, which transition to replay) is an active-learning problem, so its right score is EER-/information-like, not the local value error. Deciding when to *trust* the learned model's value or reward at a node (or fall back to the real simulator) is the regret task: the score should rank nodes by the excess error of the value head over the true value. Detecting unfamiliar states is OOD detection and needs density information. Benchmarking an ensemble value head on one of these and using it for another is exactly the mismatch measured here. A cheap check for MuZero: with many rollouts per state, the Monte Carlo return distribution plays the role of the "repeated labels", giving a realized regret for the value head against which `Ê` can be scored by n-AuReC.
- **Power grid topology control (my inference):** a typical deployment is "act with the agent unless it is unsure, else fall back (do-nothing, expert rule, or a `grid2op` `simulate` check)". That is a selective/regret trade-off with `λ ∈ [1/2, 1]`: rejecting high total risk catches inherently hard situations (where every action is bad, high `A*`), rejecting high regret catches situations where the agent is wrong but a better action exists. Only the latter is worth an expensive search, so a fallback trigger should be evaluated by selective regret, with `p*` approximated by simulating several actions per state.
- **Calibration taxonomy paper:** the realized/expected distinction and the per-loss forms of `E*` (log, Brier, 0/1) give a clean way to place "epistemic calibration" (does `Ē` match `E*`?) as a branch of the taxonomy, distinct from classical calibration of `q` itself.
- **RL theory:** regret here is per-input excess loss of a predictor, not the cumulative regret of online learning, but the λ-family is a constrained-MDP-style result (KKT multipliers turning two constraints into one score), the same mechanism as Lagrangian methods for safe RL.

**Check yourself**

1. Why is the mutual information of a Bayesian model an estimate of the regret, and why can it still rank inputs badly by *realized* regret? Use the two failure cases from the toy example.
2. In Theorem 1 the weight on the aleatoric part is `1 − λ ≤ 1/2`. Explain from the constraint structure why aleatoric uncertainty can never be weighted more than the regret, and what kind of constraint pushes `λ` to 1.
3. On CIFAR-10H, selective prediction and the regret task rank the methods almost identically (0.96). Why does this not show that they are the same task, and what change to the training made them diverge on Treeversity#6?

<details><summary>Answers</summary>

1. Under log loss the posterior expectation of the regret `ℓ(H, y) − ℓ(h(x,θ), y)` over `(θ, y) ~ p(θ, y | x, D)` equals `I(y; θ | x, D)`, so MI is the Bayes estimate of `E*` *if the posterior is right*. Realized regret is evaluated under the single true `θ*`. If all posterior samples agree on a wrong answer (`x3`), MI ≈ 0 while `KL(p* ‖ q)` is large: the posterior is overconfident, which no posterior expectation can reveal. If samples disagree symmetrically around the truth (`x4`), MI is large but the averaged predictive is correct, so realized regret is zero.
2. The risk constraint involves `T* = A* + E*` (weight `ν_r` on both parts), the regret constraint only `E*` (weight `ν_γ`). The Lagrangian score is proportional to `ν_r A* + (ν_r + ν_γ) E*`, so `E*` always gets at least as much weight as `A*`, which gives `λ = (ν_r + ν_γ)/(2ν_r + ν_γ) ≥ 1/2`. When the regret constraint is the only binding one (`ν_r = 0`), `λ = 1`; when only the risk constraint binds (`ν_γ = 0`), `λ = 1/2`.
3. The two tasks order inputs by `T*` and by `E*`. If most of the risk is regret (single-label training leaves the model far from the annotator distribution), the two orderings nearly coincide, so any score that is good for one is good for the other: agreement comes from the data, not the objectives. Training on the annotator distributions lets the model approach `p*`, so the remaining risk is mostly aleatoric; the regret share fell from 0.59 to 0.37, the risk–regret correlation from 0.95 to 0.76, and on Treeversity#6 the method rankings decoupled (0.25) while staying seed-stable (0.82).

</details>
