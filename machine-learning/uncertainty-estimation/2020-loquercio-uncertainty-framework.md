---
title: "A General Framework for Uncertainty Estimation in Deep Learning"
authors: ["Antonio Loquercio", "Mattia Segù", "Davide Scaramuzza"]
year: 2020
venue: "IEEE Robotics and Automation Letters 5(2), 2020 (arXiv v1 Jul 2019, v4 Feb 2020)"
link: "https://arxiv.org/abs/1907.06890"
added: 2026-11-30
category: "machine-learning/uncertainty-estimation"
tags: ["uncertainty", "aleatoric", "epistemic", "assumed-density-filtering", "mc-dropout", "law-of-total-variance", "post-hoc", "sensor-noise", "robotics", "nll"]
---

# Loquercio et al. 2020 — push known sensor noise through a trained network as a Gaussian, add test-time dropout, and combine both into one variance without retraining

**Main reference:** [A General Framework for Uncertainty Estimation in Deep Learning — A. Loquercio, M. Segù & D. Scaramuzza (2020), IEEE RA-L](https://arxiv.org/abs/1907.06890) (journal DOI [10.1109/LRA.2020.2974682](https://doi.org/10.1109/LRA.2020.2974682)) — about 8 pages plus a short supplement, from the Robotics and Perception Group at UZH/ETH. Read closely: Section III (all of it, it is short). III-A sets up the input noise model and the assumed density filtering (ADF) pass (Eqs. 1–9); III-B brings in MC dropout (Eqs. 10–11), Lemma III.1 (picking the dropout rate after training, Eq. 13) and Lemma III.2 (the total variance, Eq. 16). Then read the proof in Supplement VI-A next to Lemma III.2; it is the law of total variance, although the paper never names it. In Section IV, read Tables I–III slowly with the NLL definition from Sec. IV at hand (lower is better; the variance enters directly, it is not a standard deviation) and with an eye on the "Re-train" column. Skim the quadrotor part (Table IV, Fig. 5) unless you care about learned dynamics compensation. Section V (Fig. 6, NLL versus number of samples `T`) and Table S1 (wrongly assumed sensor noise) are short and worth reading for the limits. Code: [uzh-rpg/deep_uncertainty_estimation](https://github.com/uzh-rpg/deep_uncertainty_estimation) (MIT); video: [youtu.be/X7n-bRS5vSM](https://youtu.be/X7n-bRS5vSM).

**Further reading:**
- [Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning — Y. Gal & Z. Ghahramani (2016), ICML](https://arxiv.org/abs/1506.02142) — the MC-dropout half of the framework and the "Gal et al." baseline; read it for why Bernoulli dropout is a variational posterior over weights.
- [Lightweight Probabilistic Deep Networks — J. Gast & S. Roth (2018), CVPR](https://arxiv.org/abs/1805.11327) — the ADF half: moment-matched propagation of activation means and variances through CNN layers, with the closed forms this paper only cites; also the "Gast et al." baseline (trained, not post-hoc).
- [What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision? — A. Kendall & Y. Gal (2017), NeurIPS](https://arxiv.org/abs/1703.04977) — the competing way to get aleatoric uncertainty: learn a heteroscedastic variance head with a likelihood loss and add MC dropout; the strongest baseline here.
- [Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles — B. Lakshminarayanan, A. Pritzel & C. Blundell (2017), NeurIPS](https://arxiv.org/abs/1612.01474) — the main alternative for the model-uncertainty term (cited but not compared); same total-variance mixture, with ensemble members instead of dropout masks.

**Why this matters** — Robotics stacks want a variance with every network output, so they can fuse it with other sensors or fall back to a safe controller. The usual recipes all need something the deployed model does not have: a variance head and a likelihood loss (Kendall & Gal), probabilistic layers trained end to end (Gast & Roth), or dropout used during training (Gal & Ghahramani). They also ignore something the engineer does know: the noise level of the sensor. This paper turns an already trained network into a predictive distribution in two steps. First, the datasheet noise is pushed through the network as a Gaussian by moment matching. Second, dropout is switched on at test time, and its rate is fitted afterwards on held-out data. The two are combined by the law of total variance. The transferable lessons are that input noise and weight uncertainty interact and should be propagated together rather than added, and that a single dropout rate fitted after training works as a cheap recalibration knob. The empirical case is thinner than the abstract suggests (see the caveats).

**Core ideas**

*The problem and the split.* A trained network `f_ω` maps an input to a prediction. The total predictive variance has two sources. Data uncertainty is noise in the observation, here only sensor noise on the input. Model uncertainty comes from not knowing the weights `ω`. The paper's claim is that the second depends on the first: a noisy input lands in a different place of input space for every noise draw, so the spread across plausible weights should be evaluated on the noisy input distribution and not on the clean point.

*Input noise model (Eq. 1).* The observed input `x` is treated as the mean of a Gaussian over the true input `z`:

```
q(z⁽⁰⁾ | x) = N(z⁽⁰⁾; x, v⁽⁰⁾)

x      observed input (image pixels, flow, state vector)
z⁽⁰⁾   true, unobserved input
v⁽⁰⁾   per-element sensor noise variance, known from a datasheet or system identification
```

The steering experiments use `v⁽⁰⁾` = 2 grayscale levels, the optical-flow experiments 2 pixels.

*Assumed density filtering through the layers (Eqs. 4–9).* Exact propagation of a Gaussian through ReLUs and pooling gives a non-Gaussian, correlated mess. ADF keeps the approximation simple. Every layer's activations `z⁽ⁱ⁾` are approximated by a fully factorized Gaussian, and the layer is applied by matching its first two moments:

```
q(z⁽⁰:ˡ⁾) ≈ q(z⁽⁰⁾) Π_i q(z⁽ⁱ⁾),     q(z⁽ⁱ⁾) = Π_j N(z_j⁽ⁱ⁾; μ_j⁽ⁱ⁾, v_j⁽ⁱ⁾)

μ⁽ⁱ⁾ = E_{q(z⁽ⁱ⁻¹⁾)}[ f⁽ⁱ⁾(z⁽ⁱ⁻¹⁾) ]        (Eq. 8)
v⁽ⁱ⁾ = V_{q(z⁽ⁱ⁻¹⁾)}[ f⁽ⁱ⁾(z⁽ⁱ⁻¹⁾) ]        (Eq. 9)
```

The paper states that these moments are analytic for convolution, deconvolution and ReLU, and approximate for max-pooling, but it does not write the formulas; they are in Gast & Roth and Frey & Hinton. For completeness (standard results, not from the paper): a linear layer `Wz + b` maps `(μ, v)` to `(Wμ + b, W²v)` with `W²` the elementwise square, because independence is assumed. For ReLU, with `h ~ N(m, s²)` and `a = m/s`:

```
E[ReLU(h)]  = m Φ(a) + s φ(a)
E[ReLU(h)²] = (m² + s²) Φ(a) + m s φ(a)          Φ, φ: standard normal cdf and pdf
```

Why ADF rather than sampling the input noise: one deterministic pass gives a mean and a variance for every output, while sampling would multiply the already needed dropout samples by a second Monte Carlo loop. The price is the factorization. Cross-covariances between units are dropped after every layer, and units that share the same noisy inputs are correlated. This can under- or overestimate the data variance, depending on the signs of the downstream weights; the toy below shows an underestimate of about a third. The paper does not discuss this, even though its own motivation is that other methods "underestimate" uncertainty.

*Model uncertainty by test-time dropout (Eqs. 10–11).* Following Gal & Ghahramani, the weight posterior is approximated by a Bernoulli (dropout) distribution with rates `Φ`, and the classic MC-dropout variance is the sample variance of `T` stochastic forward passes:

```
p(ω | X, Y) ≈ q(ω; Φ) = Bern(ω; Φ)
σ²_model = (1/T) Σ_t (y_t − ȳ)²,     ȳ = (1/T) Σ_t y_t
```

The twist is that the network was usually not trained with dropout. For the steering network, dropout layers are added after every convolution and fully connected layer and switched on only at test time. The training-time dropout rate is not reported, and neither are the fitted rates.

*Choosing the dropout rate after training (Lemma III.1, Eq. 13).* With no training-time dropout there is no rate to inherit. The paper argues that a trained network already predicts the targets well, so the dropout rate should make the predictive distribution match the data distribution in KL. Assuming Gaussian outputs and vanishing target noise (`σ_gt → 0`), this reduces to minimizing the Gaussian NLL of held-out targets:

```
Φ* = argmin_Φ  Σ_d [ ½ log σ_tot^d(Φ) + (y_gt^d − y_pred^d(Φ))² / (2 σ_tot^d(Φ)) ]

d          index of a held-out sample
σ_tot^d    total predictive variance for sample d (Eq. 16, depends on Φ)
y_pred^d   mean prediction for sample d (also depends on Φ)
```

In practice this is a grid search over 20 log-spaced rates in `[0, 1]`. The step from KL to this objective is asserted, not derived. My reading: this is one-parameter post-hoc recalibration of the variance, the same move as temperature scaling, with the dropout rate as the temperature. Because `σ_gt → 0` is assumed, all residual error must be explained by `σ_tot`, so target noise ends up inflating the "model" term.

*Total variance (Lemma III.2, Eq. 16).* Each of the `T` passes is an ADF pass (input `(x, v⁽⁰⁾)`) with a fresh dropout mask, giving an output mean `μ_t⁽ˡ⁾` and an output variance `v_t⁽ˡ⁾`. Then:

```
μ      = (1/T) Σ_t μ_t⁽ˡ⁾                                  prediction
σ_tot  = (1/T) Σ_t v_t⁽ˡ⁾  +  (1/T) Σ_t (μ_t⁽ˡ⁾ − μ)²       variance (not a std)
          ─────────────────     ─────────────────────
          data term:            model term:
          E_ω[ Var(y | ω) ]     Var_ω( E[y | ω] )
```

This is the law of total variance over the dropout mask, which the supplementary proof derives step by step. The point the paper stresses is the second term: the means `μ_t⁽ˡ⁾` come from the ADF pass, so they already average over the input noise, and the model term depends on `v⁽⁰⁾`. That is the claimed advantage over adding a separately computed MC-dropout variance on the clean input. In the toy below this coupling barely changes the model term; the large difference comes from the data term.

*Algorithm.*

```
offline: replace each layer of the trained net by its ADF version; insert dropout layers
         grid-search the dropout rate Φ on held-out data by Eq. 13
online:  for t = 1..T:  (μ_t, v_t) = ADF-forward(x, v⁽⁰⁾; dropout mask ~ Bern(Φ))
         return μ = mean_t μ_t,   σ_tot = mean_t v_t + var_t μ_t
```

Cost is `T` forward passes, each about twice a normal pass (means and variances). With `T = 20` the paper reports about 10 Hz; Fig. 6 shows NLL flattening as `T` grows.

*Results.* All baselines are retrained with their own losses; the proposed method reuses the deterministic network.

- Steering angle regression, Udacity, DroNet-style ResNet (Table I): RMSE 0.09 (Gal 0.09, Gast 0.10, Kendall 0.11); explained variance 0.81 (Gal 0.83, Kendall 0.75; the Gast cell is empty in the arXiv PDF); NLL −1.0 (Gal −0.72, Gast −0.89, Kendall −1.1). So on the paper's first benchmark Kendall et al. have the best NLL and Gal et al. the best EVA. The claim of outperforming the state of the art "on each task" does not hold here.
- Future motion of objects as optical flow, DAVIS 2016, FlowNet2S (Table II): EPE 5.91 (Gal 5.99, Gast 6.12, Kendall 6.79), KL 45.1 (50.1–56.7), NLL 4.07 against 5.28 for the runner-up (Kendall). This is the clearest win, on a task where the input noise is large and well motivated.
- CIFAR-10 classification (Table III): accuracy 94.0 % (Gal 93.2, Gast 93.7), NLL 2.65 (Gal 4.79, Gast 15.2). Kendall is omitted because it "failed to converge" on classification. The paper does not say how the softmax is handled under ADF, which network was used, how the NLL is defined for classes, or what `T` and the dropout rate were. These numbers cannot be interpreted without the code. Gast's 15.2 is suspiciously large for a method that reaches 93.7 % accuracy.
- Quadrotor dynamics compensation in simulation, RotorS (Table IV): an MLP predicts 6-D linear and angular acceleration corrections to a nominal model, and its correction is skipped whenever `σ_tot` exceeds 5× the mean held-out uncertainty. Tracking RMSE: circle 0.271 m nominal, 0.086 Faessler et al., 0.086 MLP, 0.084 gated MLP; lemniscate 0.299, 0.298, 0.255, 0.234. Gating adds 2 % and 8 %. The MLP architecture and the `T` used in the loop are not stated. The main text says the MLP sees the state `(v, v̇, ω, ω̇)`, while the appendix lists 24 features including quaternions and thrusts.
- Robustness to wrong sensor noise (Table S1, steering, log-likelihood, higher is better, assumed `v̂⁽⁰⁾ = 0.01`): at real noise 0.01 the method scores 0.95 against Kendall's 0.99; at 0.05 it ties Kendall at 0.3 (Gal 0.35, Gast 0.37); at 0.1 it is best with 0.11 (Kendall −0.11). So the method wins only when the noise is ten times larger than assumed, and loses at matched noise, where its modelling assumption is exactly right. The units are not given and do not obviously match the "2 grayscale levels" of Sec. IV.

*Caveats.*
- The ADF data term is not exact even for a single hidden layer, because it drops correlations between units; the sign of the error depends on the weights.
- No dedicated out-of-distribution test. The motivation in the abstract is out-of-distribution and corrupted inputs; the evidence for corrupted inputs is Table S1 and qualitative figures (dim lighting in Fig. 3, a dancer versus a car in Fig. 4).
- "No retraining" still means changing the network: dropout layers are inserted, every layer gets an ADF version, and the rate is fitted on held-out data. Whether dropout inserted into a network that never saw it degrades the mean prediction is not analysed; the reported accuracies suggest it does not, on these tasks.
- The paper states that all steering methods share one architecture, yet Kendall et al. need an extra variance output; the implementation of that baseline is not described.
- Sensor noise is the only aleatoric source. Noise in the targets (ambiguous steering, inherently unpredictable motion) is assumed away by `σ_gt → 0` and therefore gets absorbed into the fitted dropout rate, i.e. into the "model" term (my inference).
- Recurrent models are expensive, because each of the `T` samples must reprocess the whole sequence (Sec. V).

**A small example**

A two-layer ReLU network with 3 inputs, 4 hidden units and dropout `p = 0.25` on the hidden units (inverted scaling `1/(1−p)`), input `x = (0.5, −0.2, 0.4)` with sensor noise variance `v⁽⁰⁾ = 0.04` per input. Weights `W1 = [[0.8, −0.5, 0.3], [−0.4, 0.9, 0.2], [0.5, 0.5, −0.7], [0.2, −0.3, 0.6]]`, `b1 = (0.1, −0.2, 0, 0.3)`, `w2 = (1.0, −0.8, 0.6, 0.9)`, `b2 = 0.05`. Computed with NumPy (`adf_toy.py`, scratchpad); "exact" averages over all 16 dropout masks with their probabilities; brute force uses 2·10⁶ joint samples of input noise and mask.

*ADF through the hidden layer.*

```
pre-activation mean  (0.72, −0.50, −0.13, 0.70)     var (0.0392, 0.0404, 0.0396, 0.0196)
after ReLU:    mean  (0.720, 0.0004, 0.031, 0.700)   var (0.0392, 0.00005, 0.0052, 0.0196)
```

Units 1 and 4 are firmly on, unit 2 off, unit 3 near its kink, where the ReLU mean (0.031) exceeds ReLU of the mean (0).

*Variances of the output.*

```
                                        mean     data term   model term   total
Lemma III.2, exact over masks           1.4181   0.0760      0.3052       0.3812
Lemma III.2, one draw of T = 20 masks   1.4194   0.0761      0.3655       0.4417
MC dropout on clean x (Gal)             1.4000   —           0.3051       0.3051
ADF only, no dropout                    1.4181   0.0570      —            0.0570
brute force: noise only                 1.4177   0.0867      —            0.0867
brute force: noise + dropout            1.4172   E[Var|mask] 0.1063,  Var[E|mask] 0.3050,  total 0.4108
```

Three things show up. (1) The model term computed on ADF means (0.3052) is almost identical to plain MC dropout on the clean input (0.3051) and to the brute-force truth (0.3050). In this example the noise–model coupling that Lemma III.2 emphasises is negligible; the gain over Gal's method is simply the added data term. (2) The ADF data term is too small: 0.0570 instead of 0.0867 without dropout, 0.0760 instead of 0.1063 with it, about 30 % low. The dropped term is the covariance between units 1 and 4. Both read the same noisy inputs (`Cov(h1, h4) = 0.04 · 0.49 = 0.0196` before the ReLU), and both have positive output weights, contributing roughly `2 · 1.0 · 0.9 · 0.0196 ≈ 0.035` (my linear approximation, since both units are almost always active). That accounts for most of the gap. (3) With `T = 20` the model term of one run is 20 % off the exact value, which is ordinary Monte Carlo noise and the reason Fig. 6 plots NLL against `T`.

**How it connects**

- [`machine-learning/calibration/2023-perez-lebel-grouping-loss.md`](../calibration/2023-perez-lebel-grouping-loss.md) — the same law-of-total-variance structure from the other side: there, variance of the true posterior within a score level set that no recalibration can remove; here, variance over weights added to a propagated noise variance. Lemma III.1's dropout-rate fit is a single-parameter recalibration of the variance, so it can fix average calibration and nothing finer.
- [`statistics/conformal-prediction/2024-angelopoulos-conformal-foundations.md`](../../statistics/conformal-prediction/2024-angelopoulos-conformal-foundations.md) — the distribution-free alternative: wrap the network's residuals (or residuals scaled by `σ_tot`) in a conformal interval and get marginal coverage without trusting the Gaussian and ADF assumptions.
- [X006, sources of uncertainty (opf_uncertainty_gnn_claude_literature)](https://github.com/mathematiger/opf_uncertainty_gnn_claude_literature/blob/main/tracks/09-uncertainty-quantification/2026-10-11-X006-sources-of-uncertainty-beyond-aleatoric-epistemic.md) — the aleatoric/epistemic split there is broader; this paper models only input noise as aleatoric and pushes everything else into the fitted dropout term.
- **MuZero for topology control (my inference):** Grid2Op observations include forecasted loads and renewable injections whose error variance is roughly known. That is exactly a `v⁽⁰⁾`, and the representation network could be run in ADF mode to propagate forecast uncertainty into the latent state and on to the value and policy heads, while test-time dropout in the dynamics network gives a model term per unrolled step. Two cautions from this paper: the factorized ADF variance can be badly off after several layers, so validate against sampled noise first, and `T` passes per network call multiply the cost of every MCTS expansion. A post-hoc dropout rate fitted by NLL on held-out returns is a cheap baseline next to the existing affine and isotonic value recalibration.
- **Safe fallback in L2RPN agents (my inference):** the quadrotor gating (apply the learned correction only when `σ_tot` is below 5× its typical value) maps onto hybrid grid agents that hand over to do-nothing or an expert/greedy policy in unfamiliar states. Uncertainty-triggered handover is an alternative to the usual rho-threshold activation.
- **Calibration taxonomy paper:** the paper evaluates with NLL only, which mixes sharpness and calibration; it is a useful example of a "calibrated by a fitted scalar on held-out NLL" notion that should be distinguished from reliability-diagram calibration.
- **RL theory:** none obvious.

**Check yourself**

1. Lemma III.2 is the law of total variance over dropout masks. Which of its two terms changes when you replace "MC dropout on the clean input plus a separate ADF variance" by the paper's coupled version, and why did that change turn out tiny in the toy example?
2. The ADF data term in the toy was 30 % too small. Construct a change to the output weights that would make the same factorized ADF pass overestimate the data variance instead, and explain why.
3. A colleague fits the dropout rate by Lemma III.1 on held-out data for a value network whose targets (Monte Carlo returns) are very noisy, then reads the resulting model term as epistemic uncertainty to drive exploration. What goes wrong, and what does the `σ_gt → 0` assumption have to do with it?

<details><summary>Answers</summary>

1. The model term `Var_ω(E[y | ω])` changes: its inner means are now averages over the input noise (ADF means) instead of the network evaluated at the clean input. The data term is new in both cases. In the toy, the coupling barely mattered because only unit 3 was near its ReLU kink. The noise shifted its mean by about 0.03, a shift that moves the output only when that unit is kept, so the spread of the means over masks changed by about 0.0001. Coupling matters when the noise moves many units across the kink in a mask-dependent way, i.e. large `v⁽⁰⁾` relative to the margins of the pre-activations.
2. Flip the sign of one of the two correlated units' output weights, e.g. `w2_4 = −0.9`. Units 1 and 4 still co-vary positively, but now their contributions to the output cancel, so the true output variance is smaller than the sum of the individual variances. ADF, which assumes independence, keeps that sum and therefore overestimates. With the toy's numbers and no dropout: ADF still says 0.0570, brute force gives 0.0264, so ADF is now more than twice the truth. In general the dropped term is `2 Σ_{j<k} w_j w_k Cov(z_j, z_k)`, whose sign depends on the weights and the correlations.
3. Lemma III.1 picks the rate that makes `σ_tot` explain the held-out squared errors, assuming the targets are noise-free. With noisy returns, the irreducible target noise is attributed to the network, so the dropout rate is pushed up and the "model" term absorbs aleatoric noise. That term will not shrink with more data in noisy regions of state space, so an exploration bonus built on it keeps rewarding states that are merely stochastic (the noisy-TV problem). A separate aleatoric target-noise term (Kendall-style head) or a variance estimate that decreases with data (ensembles over bootstrapped data) would be needed to separate the two.

</details>
