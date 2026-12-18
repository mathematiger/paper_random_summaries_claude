---
title: "When Does Optimizing a Proper Loss Yield Calibration?"
authors: ["Jarosław Błasiok", "Parikshit Gopalan", "Lunjia Hu", "Preetum Nakkiran"]
year: 2023
venue: "NeurIPS 2023"
link: "https://arxiv.org/abs/2305.18764"
added: 2026-12-18
category: "machine-learning/calibration"
tags: ["calibration", "proper-scoring-rules", "smooth-calibration", "post-processing", "local-optimality", "cross-entropy", "logistic-regression", "structural-risk-minimization", "multicalibration", "theory"]
---

# Proper loss ⇒ calibration? — only if no Lipschitz post-processing of the predictions can still lower the loss; then the smooth calibration error is at most √(that remaining gain)

**Main reference:** [When Does Optimizing a Proper Loss Yield Calibration? — J. Błasiok, P. Gopalan, L. Hu & P. Nakkiran (2023), NeurIPS 2023](https://arxiv.org/abs/2305.18764) — a pure theory paper: about 9 pages of main text, no experiments, long appendix. NeurIPS proceedings PDF: [link](https://proceedings.neurips.cc/paper_files/paper/2023/file/e4165c96702bac5f4962b70f3cf2f136-Paper-Conference.pdf). Read closely: Section 1 (the folklore claim and the three heuristic mechanisms in 1.1), Section 2 (Definitions 2.2/2.3, Theorem 2.4, and the cross-entropy version Definitions 2.5/2.6 and Corollary 2.7), Section 3 (the squared-loss proof, half a page each direction, the core of the paper). Read Section 4 (dual/logit space, Definitions 4.3–4.5, Theorem 4.6, Lemma 4.7) once you have Section 3; it is the same proof in different coordinates. Section 5 (Claim 5.1 and the depth/SGD heuristics) is short and is where the DNN story lives. In the appendix work through the two-point counterexample (Appendix B in arXiv v2) and the tightness examples (Lemmas C.1/C.2); the iterative algorithms (Theorems F.1/F.2) and multicalibration (Theorem E.3) can be skimmed. Figure 2 (logistic regression on two overlapping uniforms) is the only picture worth studying. Appendix letters differ between the arXiv v2 and the NeurIPS PDF; I use arXiv v2 numbering. No code (none needed).

**Further reading:**
- [A Unifying Theory of Distance from Calibration — J. Błasiok, P. Gopalan, L. Hu & P. Nakkiran (2023), STOC 2023](https://arxiv.org/abs/2211.16886) — the predecessor that establishes smooth calibration error as a consistent measure (constant-factor related to the lower distance to calibration). It tells you what the guarantee `smCE ≤ √pGap` is worth.
- [Loss Minimization Yields Multicalibration for Large Neural Networks — J. Błasiok, P. Gopalan, L. Hu, A. T. Kalai & P. Nakkiran (2024), ITCS 2024](https://arxiv.org/abs/2304.09424) — the companion result: optimal squared loss over networks of size n gives multicalibration w.r.t. smaller networks for all but a few unlucky n. Same "closed under post-processing" logic, applied to subgroups rather than prediction values.
- [On Calibration of Modern Neural Networks — C. Guo, G. Pleiss, Y. Sun & K. Q. Weinberger (2017), ICML 2017](https://arxiv.org/abs/1706.04599) — the empirical counterpoint the paper has to explain: ResNets trained with cross-entropy were badly miscalibrated. The paper's answer is that those models interpolate small training sets, so test loss is far from locally optimal.
- [Calibration Error for Decision Making — L. Hu & Y. Wu (2024), FOCS 2024](https://arxiv.org/abs/2404.13503) — the decision-theoretic generalisation: Calibration Decision Loss is the best improvement any post-processing gives for any bounded proper loss. pGap here is the same idea for one loss and a restricted (Lipschitz) post-processing family.

**Why this matters** — Folklore says "train with log loss or Brier, and the model will be calibrated, because proper losses are minimised by the true probabilities". That argument only works over *all* predictors; real models minimise the loss over a restricted family that usually does not contain the truth. The paper gives the exact condition under which the folklore holds: the loss must be *locally optimal with respect to post-processing*, i.e. composing the predictor with a small Lipschitz correction `κ` must not reduce the expected loss by more than a little (the "post-processing gap", pGap). It then proves that pGap and the smooth calibration error (smCE) are polynomially equivalent, `smCE² ≤ pGap ≤ 2·smCE` for squared loss. The transferable lesson is a diagnostic and a design rule: (a) the loss drop achieved by the *best* 1-D Lipschitz recalibration map on held-out data *is* a certificate of (smooth) calibration (a restricted map such as temperature scaling only gives a lower bound on that drop); (b) a model family that can absorb such a map (one more layer) and is trained to near-optimality on the *test* distribution will be calibrated for free, while families that cannot (logistic regression with an affine logit) can be miscalibrated even at the global optimum of log loss.

**Core ideas**

*Setup.* Binary labels `y ∈ {0,1}`, a predictor `f: X → [0,1]`, data distribution `D`. Perfect calibration means `E[y | f(x)] = f(x)`. Everything is at the population level: expectations are over `D`, no samples.

*The two quantities (Definitions 2.2, 2.3).*

```
K      = { κ: [0,1] → [0,1]  :  η(v) := κ(v) − v  is 1-Lipschitz }          (allowed post-processings)

pGap(f) = E[ ℓ_sq(y, f(x)) ]  −  inf_{κ ∈ K}  E[ ℓ_sq(y, κ(f(x))) ]          ℓ_sq(y,v) = (y − v)²

smCE(f) = sup_{η: [0,1] → [−1,1], 1-Lipschitz}  E[ (y − f(x)) · η(f(x)) ]
```

`pGap` asks "how much loss can a cheap correction of the *output* still buy?". `smCE` asks "is there a smooth test function of the prediction that correlates with the residual `y − f(x)`?". For a perfectly calibrated `f`, `E[y − f(x) | f(x)] = 0`, so every test function gives 0; the Lipschitz restriction is what makes the measure robust (Kakade & Foster 2008; Błasiok et al. 2023b). Note what both quantities see: only `f(x)`, never `x`. Neither can detect a predictor that is calibrated but uninformative (the constant prediction `E[y]` has smCE = pGap = 0).

*Theorem 2.4 (squared loss).*

```
smCE(f)²  ≤  pGap(f)  ≤  2 · smCE(f)
```

Both directions come from one expansion. Take `κ(v) = v + η(v)`:

```
E[(y − f − η(f))²] = E[(y − f)²] − 2·E[(y − f) η(f)] + E[η(f)²]
```

- *Upper bound (pGap ≤ 2 smCE).* For `κ ∈ K` both `v` and `κ(v)` lie in `[0,1]`, so `|η| ≤ 1` and `η` is an admissible smCE test function. The middle term is at most `2·smCE` and the last is ≥ 0, so no `κ` can reduce the loss by more than `2·smCE`.
- *Lower bound (smCE² ≤ pGap).* Take the optimal test function `η` and `β = E[(y − f)η(f)] = smCE ≤ 1`. Use `κ(v) = clip_{[0,1]}(v + β η(v))`. Then the loss drops by `2β² − β² E[η²] ≥ β²`, and clipping only helps. `βη` is still 1-Lipschitz because `β ≤ 1`, so this `κ` is in `K`.

This is the whole paper in miniature: *a gradient step in function space along the witness η of miscalibration is itself a Lipschitz post-processing*. If the family is closed under such steps and you are at a local optimum, the witness must be weak. Both constants are tight (Lemma C.1: `pGap ≈ 2 smCE`, Lemma C.2: `pGap = smCE²`; see the toy example below for C.1).

*Why cross-entropy needs a new idea (Appendix B, Section 4).* Plug log loss into the same definition and it breaks. Two points with equal mass, `E[y|x₀] = 0.1`, `E[y|x₁] = 0.9`, predictor `f(x₀) = ε`, `f(x₁) = 1 − ε`. As `ε → 0`, smCE tends to 0.05 (bounded) but the log-loss gap goes to infinity, because log loss explodes on the wrong-side labels and a tiny shift in `v` gains an unbounded amount. So the post-processing has to live where log loss is well behaved: in *logit space*. That is also where a network actually applies a final layer, so it is the right space for the DNN argument anyway.

*General proper losses via convex duality (Section 4).* Every proper loss on binary labels can be written through a convex `ψ` and a "dual" prediction `t` (Lemma 4.2, Definition 4.3):

```
dual(v)          = ℓ(0, v) − ℓ(1, v)                         (t, e.g. the logit)
ℓ(y, v)          = ψ(dual(v)) − y · dual(v)
ℓ^(ψ)(y, t)      = ψ(t) − y t,    prediction recovered as v = ∇ψ(t),  ∇ψ ∈ [0,1]

cross-entropy:   t = ln(v / (1 − v)),   ψ(t) = ln(1 + eᵗ),   ∇ψ = sigmoid
squared loss:    t = 2v − 1,  ψ piecewise: 0 (t<−1), (t+1)²/4 (|t|≤1), t (t>1)
λ-smooth ψ:      |∇ψ(t) − ∇ψ(t')| ≤ λ |t − t'|          (sigmoid: λ = 1/4)
```

The post-processing family and the calibration measure move to the dual space with the constants swapped around by `λ` (Definitions 4.4, 4.5):

```
K_λ           = { κ(t) = t + η(t) :  η 1-Lipschitz,  |η| ≤ 1/λ }                  (cross-entropy: shift logits by ≤ 4)
pGap^(ψ,λ)(g) = E[ℓ^(ψ)(y, g(x))] − inf_{κ∈K_λ} E[ℓ^(ψ)(y, κ(g(x)))]
smCE^(ψ,λ)(g) = sup_{η: R → [−1,1], λ-Lipschitz}  | E[(y − f(x)) η(g(x))] |,     f = ∇ψ(g)

Theorem 4.6:   smCE^(ψ,λ)(g)² / 2  ≤  λ · pGap^(ψ,λ)(g)  ≤  smCE^(ψ,λ)(g)
Corollary 2.7 (cross-entropy, λ = 1/4):   2·smCE² ≤ pGap ≤ 4·smCE
Lemma 4.7:     smCE(f) ≤ smCE^(ψ,λ)(g)          (dual-space smooth calibration controls the usual one)
```

The proof is Section 3 again, with a second-order bound from λ-smoothness replacing the exact quadratic expansion; Lemma 4.7 holds because a 1-Lipschitz test function `η` of `f = ∇ψ(g)` is, as a function of `g`, the composition `η ∘ ∇ψ`, which is λ-Lipschitz since `∇ψ` is. Why the bound `|η| ≤ 1/λ`: the logit shift must be big enough to realise the "gradient step" from the squared-loss proof after mapping back through the sigmoid (my reading of why the constant has that form).

*From local optimality to algorithms (Section 5).* If the family `F` is closed under composition with every `κ ∈ K` and a complexity measure satisfies `μ(κ ∘ f) ≤ μ(f) + 1`, then (Claim 5.1)

```
f* ∈ argmin_{f ∈ F}  E[ℓ_sq(y, f(x))] + λ μ(f)     ⇒    pGap(f*) ≤ λ,   smCE(f*) ≤ √λ
```

Proof in one line: applying the best `κ` costs at most `λ` in penalty, so at the optimum it cannot have gained more than `λ` in loss. The appendix turns this into two procedures (Theorems F.1/F.2): a local search that increases complexity in steps of `b` while the optimal loss still drops by more than `α` (stops after at most `1/α` steps, ends with pGap ≤ α), and a regularised version with `λ = α/b`. For networks, `μ` is depth (or size): one extra small layer on the output can implement `κ`.

*The DNN story (Sections 1.1, 5.2, 5.3), heuristic.* Three mechanisms are offered, none proved: (1) a well-trained modern network's *test* loss cannot be improved much by adding a layer and retraining, hence pGap is small and the network is calibrated; (2) implicit regularisation acts like the SRM penalty above; (3) SGD would pick up the cheap post-processing gain anyway before training ends. It also reconciles the history: older small nets were calibrated (Niculescu-Mizil & Caruana 2005), 2017-era ResNets were not (Guo et al.), because the latter interpolate small training sets, so local optimality holds on the train set but not on the test distribution. Modern large models trained on huge data with train ≈ test loss are again calibrated (Minderer et al. 2021). The authors are explicit that turning this into a theorem hits definitional barriers ("what is a natural distribution?").

*Logistic regression (Figure 2, Section 1).* The scikit-learn user guide claims `LogisticRegression` is well calibrated by default because it minimises log loss; the paper shows this is false in general. With `y = 0, x ~ U[−3,1]` and `y = 1, x ~ U[−1,3]` (each with probability ½), the log-loss-optimal logistic regressor is visibly miscalibrated. The family "logit affine in x" is not closed under Lipschitz post-processing, so global optimality inside it says nothing about pGap. The toy example below puts numbers on this.

Caveats I would flag:
- *No experiments.* The claim that well-trained DNNs have small pGap is never measured, although it would be cheap to measure (fit a Lipschitz logit correction on a held-out split and report the loss drop). The paper is a theorem plus a plausibility argument.
- *Population vs finite sample.* pGap is defined on the true distribution. On the training set an interpolating model trivially has pGap ≈ 0; what matters is pGap under the test distribution, which is exactly what is unknown for an overfitting model. Generalisation is explicitly out of scope.
- *smCE is a weak measure.* It only sees smooth structure of the residual as a function of the prediction. A predictor can have smCE ≈ 0.01 and a binned/L1 calibration error ≈ 0.12 at the same time (toy example). The guarantee `smCE ≤ √pGap` is also square-rooted: a log-loss drop of 0.0025 only certifies smCE ≤ 0.05 (cross-entropy constants: smCE ≤ √(pGap/2)).
- *Binary only.* Multiclass, top-label confidence calibration (what Guo et al. measure) and soft-label targets are not covered; the authors "expect" an extension. (My inference: the proofs use the label only through `E[y | prediction]` and the losses are linear in `y`, so soft targets in `[0,1]` should go through for the binary case.)
- *The post-processing only sees `f(x)`.* Calibration in this sense says nothing about subgroup errors (grouping loss); the multicalibration extension (Theorem E.3) needs post-processings `t + β w(x, t)` that look at `x`, i.e. a much richer closure assumption.
- *Temperature scaling is not literally in `K_λ`.* `t ↦ t/T` shifts logits by an unbounded amount (my observation); a clipped version is. Platt/temperature scaling are discussed only as post-hoc fixes without guarantees.

**A small example**

Computed with `cvxpy` (LP for smCE, QP for pGap over the discretised prediction values, with the Lipschitz constraints imposed between neighbouring sorted predictions).

*Tightness of the upper bound (Lemma C.1), ε = 0.1.* Two points, mass ½ each, labels deterministic: `y = 0` at `x₀`, `y = 1` at `x₁`. The predictor is underconfident: `f(x₀) = 0.4`, `f(x₁) = 0.6`.

```
smCE  = 0.0400   (= ε/2 − ε²)         witness: any η with η(0.6) − η(0.4) = 0.2, e.g. −0.1 / +0.1
pGap  = 0.0700   (= ε − 3ε²)          best κ: 0.4 → 0.3, 0.6 → 0.7  (η(v)=κ(v)−v must change by ≤ 0.2)
check : smCE² = 0.0016 ≤ 0.0700 ≤ 0.0800 = 2·smCE
```

The Lipschitz constraint is what keeps the correction from jumping straight to 0 and 1: the two predictions are only 0.2 apart, so `η` can differ by at most 0.2 between them. That is exactly why both measures are "small" even though the predictor is far from the (deterministic) truth.

*Figure 2 logistic regression, by numerical integration on a fine grid (1200 cells on [−3,3]).*

```
truth:      E[y|x] = 0 (x < −1),  0.5 (|x| ≤ 1),  1 (x > 1)
LR optimum: sigmoid(1.447 x)   (intercept 0 by symmetry), log loss 0.4244

x        −2.0   −1.0   −0.5   +0.5   +1.0   +2.0
f(x)     0.052  0.190  0.326  0.673  0.809  0.947
E[y|x]   0      0      0.5    0.5    0.5    1

                          smCE     pGap (sq.)   Brier    L1 calib. error E|E[y|f]−f|
LR optimum                0.0123   0.0132       0.1466   0.1178
after 1 best κ            0.0046   0.0044       0.1335   0.0524
after 2 best κ            0.0021   0.0021       0.1291   —
constant 0.5              0        —            0.2500   0
Bayes predictor           —        —            0.1250   0
```

Three things to read off. (1) The global log-loss optimum of a restricted family is miscalibrated: in the middle band it predicts 0.19–0.81 where the truth is 0.5. (2) Theorem 2.4 holds with room: `0.00015 ≤ 0.0132 ≤ 0.0246`. (3) "Adding a layer" works: each round of applying the best Lipschitz `κ` (which the logistic family cannot represent, but a family with one more layer could) cuts pGap and smCE by a factor of 2–3 and moves the Brier score towards the Bayes value 0.125. And the caveat: smCE of the LR optimum is only 0.012 while its L1 calibration error is 0.118. The residual flips sign around the jump of the truth at `f ≈ 0.19`, and a 1-Lipschitz test function cannot follow such a jump, so smCE barely registers it.

**How it connects**

- [Truthful Calibration Errors for Multi-Class Prediction](2026-lu-truthful-calibration.md) — same group (Hu). There, a calibration error is designed so that its expectation splits into a bias part plus `m/n` times a proper loss; here, a proper loss's improvability under post-processing *is* the calibration error. Both make "calibration error = something a proper loss can still gain" precise.
- [Beyond Calibration: Estimating the Grouping Loss](2023-perez-lebel-grouping-loss.md) — the complementary half of the proper-loss decomposition. pGap only measures the part of the loss that a function of `f(x)` can recover (the calibration term); grouping loss is what is left inside a level set of `f`, which no post-processing in `K` can touch.
- [On the Usefulness of the Fit-on-the-Test View](2025-kangsepp-fit-on-the-test.md) — evaluating calibration by fitting a calibration map on test data. pGap is precisely "the loss improvement of the best fitted map from a Lipschitz family", so this paper supplies the theorem that justifies that evaluation view, and the √ relation tells you how to convert a loss drop into a calibration bound.
- [Mixture density networks (OPF literature, X015)](https://github.com/mathematiger/opf_uncertainty_gnn_claude_literature/blob/main/tracks/09-uncertainty-quantification/2026-10-27-X015-mixture-density-networks.md) — states the textbook version (cross-entropy/MSE heads recover the class posterior at the optimum). This paper is the correction: that holds at the global optimum over all functions, and over a restricted family only if the family is closed under output post-processing.
- [Sources of uncertainty beyond aleatoric/epistemic (OPF literature, X006)](https://github.com/mathematiger/opf_uncertainty_gnn_claude_literature/blob/main/tracks/09-uncertainty-quantification/2026-10-11-X006-sources-of-uncertainty-beyond-aleatoric-epistemic.md) — "calibrated on average but wrong per regime" is the multicalibration gap; Theorem E.3 says what closure property would remove it.
- *Calibration taxonomy paper:* gives a clean axis for a taxonomy: loss-based measures (pGap, CDL: "how much could a post-processing still gain?") versus test-function-based measures (smCE, ECE: "how strongly does a witness correlate with the residual?"), with Theorem 2.4/4.6 as the bridge and the post-processing family as the parameter. Also a clean example of the population-vs-finite-sample distinction: every statement is population-level, and the interpolation argument shows why that matters.
- *UQ lecture:* Theorem 2.4 with its half-page proof and the logistic-regression counterexample make a self-contained slide pair: "proper loss ⇏ calibration; proper loss + closure under post-processing + local optimality ⇒ calibration".
- *MuZero (currently parked):* the affine/isotonic recalibration in `value_recalibration.py` is a post-processing fitted on held-out data. The affine map's loss drop is a lower bound on pGap (a miscalibration *detector*); to get a calibration *certificate* you would fit a flexible Lipschitz map (e.g. a spline with slope constraints) and use `smCE ≤ √pGap`. Isotonic maps are not Lipschitz, so they sit outside `K`. Caveats for that use: the value/reward heads are multiclass (two-hot), the prior head is trained against soft MCTS visit targets, and the targets are bootstrapped and non-stationary, all outside the theorem. Power grid topology control otherwise: none obvious.

**Check yourself**

1. Logistic regression attains the global minimum of log loss within its family. Why does Theorem 4.6 not then imply that it is calibrated, and what property would a model family need for "global optimum within the family" to imply small smCE?
2. In the proof of `smCE² ≤ pGap` for squared loss, why is it important that `β = E[(y − f)η(f)] ≤ 1`, and what would go wrong with an `η` that is 1-Lipschitz but bounded by 10?
3. A colleague fits temperature scaling on a validation set; the validation log loss drops from 0.312 to 0.311. What can you conclude about calibration from this paper, and what can you not conclude?

<details><summary>Answers</summary>

1. The theorem needs local optimality with respect to the post-processing family `K_λ`: composing the predictor with `t ↦ t + η(t)` must not lower the loss much. Global optimality inside a family only implies this if `κ ∘ g` is again in the family. For logistic regression `κ ∘ g` is a non-affine function of `x` (for non-linear `η`), so it is outside the family, and the optimum can leave a large post-processing gain on the table (toy example: pGap 0.013, L1 calibration error 0.12). A family closed under composition with Lipschitz output maps (e.g. networks where one extra small layer is allowed, Claim 5.1) does have the implication, with `smCE ≤ √λ` for penalty `λ` per unit of added complexity.
2. The bound `|β| ≤ 1` and `|η| ≤ 1` are used twice. First, `βη` must be 1-Lipschitz so that `κ(v) = v + βη(v)` lies in `K`; with `|β| ≤ 1` (true because `|y − f| ≤ 1` and `|η| ≤ 1`) this is automatic. Second, the gain is `2β² − β²E[η²]`, and `|η| ≤ 1` keeps the quadratic term at most `β²`, leaving at least `β²`. With `|η|` up to 10 the quadratic term could exceed the linear gain, so you would have to shrink the step to `cη` with `c = β/E[η²]`, which only gains `β²/E[η²]` and gives the weaker `smCE² ≤ 100·pGap` (and `β` itself could exceed 1). The bound on the test functions and the Lipschitz constant of the post-processing are matched on purpose; in dual space the same matching produces the `1/λ` bound on the logit shift and the λ-Lipschitz test functions.
3. Less than one would hope. The drop of 0.001 is the gain of *one particular* post-processing, so it is a *lower* bound on pGap, not an upper bound; with Corollary 2.7 it only says the model is at least slightly miscalibrated (dual `smCE^(ψ,1/4) ≥ pGap/4 ≥ 0.00025`). To certify calibration you need the gain of the *best* map in `K_{1/4}` (a flexible Lipschitz logit correction with shifts bounded by 4). If that best map also gains only about 0.001, then `2·smCE² ≤ 0.001`, so the dual smooth calibration error, and by Lemma 4.7 `smCE(f)`, is at most about 0.022 on the validation distribution. Even then you cannot conclude that the binned ECE is small (smCE can be much smaller), that the bound transfers to a shifted test distribution, or anything about multiclass top-label calibration, since the theorem is binary.

</details>
