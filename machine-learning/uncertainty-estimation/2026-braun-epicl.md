---
title: "EpICL: Epistemic Tabular Foundation Models for Full Bayesian Inference"
authors: ["Sacha Braun", "Michael I. Jordan", "Francis Bach", "David Holzmüller"]
year: 2026
venue: "arXiv preprint (stat.ML), v1 Dec 2026"
link: "https://arxiv.org/abs/2612.04473"
added: 2026-12-05
category: "machine-learning/uncertainty-estimation"
tags: ["tabular-foundation-models", "in-context-learning", "prior-fitted-networks", "student-t-process", "warped-gp", "joint-predictive", "epistemic", "aleatoric", "copula", "active-learning", "treatment-effects", "bayes-risk"]
---

# EpICL — put a warped Student-t process head on a tabular foundation model, train it on the joint likelihood of the whole query block, and you get correlated predictions, an epistemic/aleatoric split and valid intervals for sums and averages

**Main reference:** [EpICL: Epistemic Tabular Foundation Models for Full Bayesian Inference — S. Braun, M. I. Jordan, F. Bach & D. Holzmüller (2026), arXiv preprint](https://arxiv.org/abs/2612.04473) — Inria / ENS / UC Berkeley / NVIDIA; main text plus a very long appendix (A–J). Read closely: Section 1 for why marginal outputs are the bottleneck, all of Section 2 (the kernel on learned features, exact conditioning, the Student-t scale correction `κ`, the warp, the latent variant EpICL-Lat, copula transfer, and the epistemic/aleatoric definitions) and the Fig. 2 caption, which is the only place the whole pipeline appears in one picture (there are no algorithm boxes). Section 3 is short but matters: which parts of the frozen trunk are trained, the context-size curriculum, float64 and jitter, and the random-feature fallback for large contexts. In Section 4, read Fig. 3 (Elo on joint NLL, BeyondArena) together with Table F.1, then Figs. 4–8 one application at a time; each needs its appendix (I.1.5–I.1.9, I.2) for the protocol. Appendix A has the derivations (Prop. A.7 is the variance split), D the ablations (D.1 head, D.2 latent, D.3 neural-process baselines), G the compute. Skim Related Work. The Limitations section (6) is honest and worth reading in full. Code and weights: [ElSacho/EpICL](https://github.com/ElSacho/EpICL) (as given in the paper).

**Further reading:**
- [Transformers Can Do Bayesian Inference — S. Müller, N. Hollmann, S. Pineda Arango, J. Grabocka & F. Hutter (2022), ICLR](https://arxiv.org/abs/2112.10510) — the prior-fitted-network idea EpICL inherits: sample tasks from a prior, train a transformer to predict held-out labels, get approximate posterior predictives in one forward pass. PFNs predict one label at a time, which is exactly the marginal limitation EpICL removes.
- [Accurate predictions on small data with a tabular foundation model — N. Hollmann, S. Müller, L. Purucker et al. (2025), Nature](https://doi.org/10.1038/s41586-024-08328-6) — TabPFN v2, the reference tabular foundation model; a baseline family here (TabPFN-3) and the model class whose outputs are "posterior means of the predictive" only.
- [Student-t Processes as Alternatives to Gaussian Processes — A. Shah, A. G. Wilson & Z. Ghahramani (2014), AISTATS](https://arxiv.org/abs/1402.4306) — source of the closed-form Student-t process posterior with its data-dependent scale factor; read Sec. 3 for the `κ` formula used in EpICL's head.
- [Neural Processes — M. Garnelo, J. Schwarz, D. Rosenbaum et al. (2018), ICML workshop](https://arxiv.org/abs/1807.01622) — the latent-variable route to joint predictions that EpICL-Lat resembles; the ablation in D.3 shows a latent NP head losing badly to the structured process head.

**Why this matters** — Tabular foundation models (TabPFN, TabICL, Kumo Tabular) give an excellent predictive distribution for each test row separately, but nothing about how test rows co-vary. That is enough for a point prediction or a per-row interval, and not enough for anything that combines rows: the sum over a portfolio, an average treatment effect, a batch to label in active learning, or how much of the error is irreducible noise. All of those need the joint predictive, and for a Bayesian, the joint predictive is what separates "the model does not know the function here" (correlated across nearby rows) from "the label is noisy" (independent). This paper is the reference for turning a marginal in-context learner into a joint one cheaply: keep the trunk, replace the head by a structured stochastic process whose conditioning is done exactly, and train on the joint likelihood. The transferable lesson is that good marginals do not imply good joints, and that a small analytical head can supply the joint structure that an amortized network does not learn on its own.

**Core ideas**

*The problem: marginal vs joint loss.* A PFN-style model is trained on synthetic datasets `D = (D_C, D_T)` drawn from a prior over tasks `ψ`, with context `D_C` (`n` rows) and query block `D_T` (`T` rows). The usual loss scores each query separately; EpICL scores the block jointly:

```
L_marg(θ)  = E_{ψ,D} [ −(1/T) Σ_t log q_θ(y_t | x_t, D_C) ]
L_joint(θ) = E_{ψ,D} [ −(1/T) log q_θ(y_T | X_T, D_C) ]

y_T, X_T   labels and inputs of all T query rows
q_θ        model predictive; under L_joint it must be a distribution over the whole vector y_T
```

Minimizing `L_joint` over a rich enough model class recovers the true joint posterior predictive under the prior, just as `L_marg` recovers the marginals. Why it matters: under the prior, query labels are dependent through the unknown function, so any functional of several labels needs that dependence.

*The head: a kernel on learned features.* One forward pass of the trunk gives, per row, a mean `m(x)`, an amplitude `v(x)`, features `φ(x) ∈ R^r` (`r = 32`), a noise scale `σ(x)` and the parameters of a monotone warp `w(· | x)`. The kernel is

```
k(x, x') = v(x) v(x') exp( −½ ‖u(x) − u(x')‖² ),     u = φ / √r
```

an RBF kernel in a learned feature space with input-dependent amplitude (deep kernel learning style). The point of this design: everything that requires judgement (which features matter, how smooth, how noisy) is amortized by the transformer, while the step that turns context into posterior is done by exact linear algebra, so it cannot be approximated badly.

*Exact conditioning (GP part).* With `Λ = diag(σ²)` and blocks over context `C` and queries `T`:

```
μ_T = m_T + K_TC (K_CC + Λ_C)⁻¹ (y_C − m_C)
Γ_T = K_TT − K_TC (K_CC + Λ_C)⁻¹ K_CT          posterior covariance of the function values
Σ_T = Γ_T + Λ_T                                  plus independent label noise
```

The computation runs in float64 with jitter and query blocks of at most 1K rows; exact conditioning is used up to 19K context rows.

*Student-t scale correction.* Instead of a GP the head is a Student-t process (degrees of freedom `ν ≥ 3`, one learned value). Its posterior has the same `μ_T` and the same shape, but a scale that depends on how surprising the context labels are, and more degrees of freedom:

```
β = (y_C − m_C)ᵀ (K_CC + Λ_C)⁻¹ (y_C − m_C)        Mahalanobis size of the context residuals
κ = (ν + β − 2) / (ν + n − 2)
y_T | D_C ~ t_{ν+n}( μ_T , κ Σ_T )                  (Shah et al.'s parameterization: second argument = covariance)
```

If the context residuals are larger than the kernel expects (`β > n`), `κ > 1` and all posterior variances grow; if they are smaller, variances shrink. This is how a single dataset-level amplitude gets marginalized (an inverse-Wishart prior on the kernel scale) rather than trusted. The ablation supports the choice: pinning `ν = 1000` (essentially a GP) costs +0.46 nats of joint NLL, `ν = 30` costs +0.06, a per-dataset `ν` changes almost nothing (+0.01). The final learned `ν` is not reported in the text I could read; a per-dataset variant concentrated at about 4.0–4.3.

*The warp.* Labels are modelled in a warped space: `w(· | x)` is a monotone rational-quadratic spline (32 bins on `[−4, 4]`, identity outside, initialized at identity), and the density gets the Jacobian:

```
log p(y_T | X_T, D_C) = log t_{ν+n}( w(y_T); μ_T, κ Σ_T ) + Σ_t log w′(y_t | x_t)
```

This is the warped-GP trick (Snelson et al. 2003): the process stays tractable in warped space while marginals in `y` can be skewed or heavy-tailed. Removing the warp costs +0.41 nats.

*EpICL-Lat: a latent over processes.* The single process treats kernel, noise and warp as known given the trunk outputs. EpICL-Lat adds a latent `z ∈ R^16` (Gaussian prior) that is fed into the trunk, so each draw `z_k` gives a different process. Inference uses `K = 32` draws, weighted by how well each explains the context:

```
p(y_T | X_T, D_C) ≈ Σ_k ω_k p(y_T | X_T, D_C, z_k),     ω_k = p(y_C | X_C, z_k) / Σ_j p(y_C | X_C, z_j)
L = −(1/T) log Σ_k ω_k p(y_T | X_T, D_C, z_k)
```

This is self-normalized importance sampling with the prior as proposal, built into the loss so the network learns latents that make it work. It is the strongest model, but only trained up to 5K context rows and it does not yet scale. Ablations (D.2): removing the latent +0.66 nats; uniform instead of likelihood weights +0.05; feeding `z` as an extra row instead of adding it +0.08; 20 training draws −0.02 (no real gain); a learned prior +0.04.

*Copula transfer to another TFM (KumoL-Epi).* To give an existing strong marginal model a joint law without retraining it: draw `ŷ_T` jointly from EpICL, map each coordinate to its rank under EpICL's marginal, then read off the base model's quantile at that rank:

```
u_t = F_t^Ep(ŷ_t),     y_t = F_t⁻¹(u_t)

F_t^Ep   EpICL marginal CDF of row t
F_t      base model CDF (interpolated from its 999 quantiles, exponential tails)
density: log p(y) = Σ_t log f_t(y_t) + log c(u),   log c = log p^Ep(h(y)) − Σ_t log f_t^Ep(h_t(y_t))
h_t = (F_t^Ep)⁻¹ ∘ F_t   maps a label to the value with the same rank under EpICL
```

By the probability integral transform the marginals are exactly the base model's, and the dependence (the copula) is EpICL's. "(16)" in names such as Kumo Tabular-L (16) is the number of ensemble members/views; copulas of the views are averaged. The paper cites ensemble copula coupling (Schefzik et al. 2013) and Sklar's theorem for this; in effect it is the weather-forecasting recipe applied to in-context learners.

*Epistemic vs aleatoric.* Defined through the task variable `ψ`, i.e. the law of total variance:

```
σ_e²(x_t) = Var_ψ( E[y_t | ψ] )        epistemic: what more data about this task would remove
σ_a²(x_t) = E_ψ( Var(y_t | ψ) )        aleatoric: noise given the task
```

In warped space this is closed form, `σ_e² = κ Γ_tt` and `σ_a² = κ σ²(x_t)` (Prop. A.7, via the covariance of two replicate labels at the same `x`). Because the warp is nonlinear, the split in `y` units is computed by deterministic quadrature (32-node Gauss–Hermite for noise and function, 32 quantiles of the Student-t scale mixture), so no Monte Carlo noise. For EpICL-Lat the spread of the per-draw means is added to the epistemic part. A neural-process head cannot produce this split without extra machinery, which is one reason the structured head wins.

*Training.* The head sits on a Kumo Tabular trunk (S and L sizes), frozen up to layer `L−2`; the last two in-context layers, final norm and output MLP are trained. Pretraining data come from Kumo Tabular's synthetic prior in regression form (random structural causal models on DAGs, mechanisms mixing networks, trees, GPs and simple functions; 1–100 features). A curriculum grows the context from 1 to 10K rows; only the last two stages (22K steps) exceed 1K rows. Pretraining compute is not stated in the text I could read.

*Large contexts.* Exact conditioning is cubic in `n`. With `D = 1024` random Fourier features the kernel is rank `D` and Woodbury reduces conditioning to `O(nD² + D³)` time and `O(nD)` memory (0.5 GB at `n = 60K`). Models are still trained with the exact kernel. Caveat stated by the authors: with a rank-`D` kernel the posterior variance far from the data is too small, so the epistemic part is biased downward; it only pays off when `n ≫ D`.

*Results.*

- **Joint likelihood (BeyondArena, 38 of 44 regression tasks, 3-fold CV, median context 2,551 rows).** Elo from paired joint-NLL comparisons (Table F.1, official splits): EpICL-Lat (16) 1935, EpICL (16) 1857, KumoL-Epi-Lat (16) 1844, KumoL-Epi (16) 1839, Kumo Tabular-L (16) 1703, TabICLv2 (32) 1373, exact GP 1060, deep ensemble 836. KumoL-Epi beats Kumo Tabular-L on joint NLL on 36 of 38 datasets. Caveat: the median joint NLLs I extracted from the same table (EpICL-Lat −0.195, KumoL-Epi −0.311) do not order the methods the way the Elo does; Elo aggregates pairwise wins, the median does not, but check Table F.1 before quoting either. Also: on marginal NLL Kumo Tabular-L keeps a slight edge on the official splits, and EpICL's marginals are worse on 12 datasets and on several tasks with discrete labels (a continuous warp fits those poorly). The ablation explains why: training on the joint loss alone makes marginals harder to learn (marginal-only training is 0.17 nats better on marginals and 0.15 nats worse on joints). Copula transfer is the fix: Kumo's marginals with EpICL's dependence.
- **Batch active learning (Fig. 4).** Acquisition by integrated variance reduction, `IVR(B) = tr( C_TB (C_BB + Λ_B)⁻¹ C_BT )`, the total drop in epistemic variance at the test inputs if batch `B` were labelled, built greedily with rank-one updates. EpICL-driven IVR reaches the error of random acquisition with 20–30 % fewer labels, at about one ninth of the cost of getting a joint from Kumo Tabular-L autoregressively. Small budget: 31 datasets, 20 initial labels, 10 batches of 10 from a 300-row pool; large budget: 16 datasets, 16 batches of 256.
- **Average treatment effects (Fig. 5, 240 datasets from six benchmarks).** With a T-learner, EpICL's ATE intervals cover 0.95 ± 0.03, against 0.90 for a conditional-NP head and 0.89 for a latent-NP head, and are 2.1× narrower than the CNP head's. CausalPFN covers 0.54 ± 0.06; its interval treats units as independent, which is the paper's point rather than an unfair comparison. How the T-learner interval is formed from joint draws is in Appendix I and not in the part I could read.
- **Aggregate outcomes (Fig. 6).** 90 % interval for the sum over 100 similar rows (a random test row and its 99 nearest neighbours in `x`), from 1K joint draws: EpICL covers 0.88 ± 0.04, Kumo Tabular-L 0.46, the GP 0.56, the deep ensemble 0.58. Marginal models undercover because they add variances and drop the covariances, which are large exactly for similar rows.
- **Bayes risk (Fig. 7).** The aleatoric average `A(n) = (1/T) Σ_t σ_a²(x_t)` estimates the irreducible MSE `R*` within about 8 % from 200 context rows and about 3 % from 2K rows, on 36 semi-synthetic datasets. A second estimator rescales the observed MSE by the aleatoric share: `B(n) = MSE · Σ σ_a² / Σ (σ_e² + σ_a²)`. Other decompositions put the error in the wrong bucket. How `R*` is known is not described in what I read (semi-synthetic labels suggest it is known by construction; my inference).
- **Credible intervals for `E[Y | x]` (Fig. 8).** Coverage is valid up to about 100 context rows; KumoL-Epi falls to about 0.71 at 500 rows. The "1.6–4.8× narrower than GP and ensembles" claim holds only after oracle recalibration, so it compares sharpness at matched coverage, not out-of-the-box intervals.
- **Compute.** Under a second per context at 100 or 1K rows; over full training folds 1.4× the cost of Kumo Tabular-L (1) and 4.3× of Kumo Tabular-L (16).

*Stated limitations.* Regression only (classification needs a different likelihood); exact conditioning is cubic; random features underestimate epistemic variance away from data; EpICL-Lat does not scale yet; plain EpICL treats kernel, noise and warp as known apart from the `κ` scale; large-context credible intervals are too narrow; and the Bayesian guarantees are averages over tasks drawn from the prior, not per-dataset coverage guarantees (my addition: that is the gap a conformal wrapper would close).

**A small example**

One-dimensional toy with the GP/Student-t head and fixed "trunk outputs": `m = 0`, `v = 1`, `u(x) = x` (length-scale 1), noise `σ² = 0.1`, `ν = 5`. Context `x_C = (−2, 0, 0.5)`, `y_C = (−1, 0.8, 1.1)`; two queries close together and away from the data, `x_T = (2.0, 2.2)`. Numbers from a short script:

```
μ_T = (0.333, 0.241)
Γ_T = [[0.864, 0.878],
       [0.878, 0.924]]          function values at the two queries are almost perfectly correlated
β = 2.093,  n = 3   →  κ = (5 + 2.093 − 2) / (5 + 3 − 2) = 0.849
posterior covariance κΣ_T = [[0.818, 0.746],
                             [0.746, 0.869]],   correlation 0.88,  dof ν + n = 8

split per query:  epistemic κΓ_tt = (0.733, 0.784),   aleatoric κσ² = 0.085 each
```

Now the aggregate: a 90 % interval for `y_1 + y_2`.

```
joint:          Var(sum) = 1ᵀ C 1 = 3.178    → half-width 2.871
marginals only: Var(sum) = tr C   = 1.687    → half-width 2.092
true coverage of the "marginals only" interval under the joint law: 0.788 (nominal 0.90)
```

Two rows already lose 11 points of coverage; with 100 similar rows the covariance terms dominate and the gap grows, which is the Fig. 6 effect. The Student-t correction also behaves as intended: multiplying the context labels by 3 makes them far more surprising for an amplitude-1 kernel, `β` jumps to 18.83 and `κ` to 3.64, so every posterior variance is inflated by a factor of about 3.6, whereas a GP (`κ ≡ 1`) would report the same uncertainty regardless of the label scale.

**How it connects**

- [`machine-learning/uncertainty-estimation/2020-loquercio-uncertainty-framework.md`](2020-loquercio-uncertainty-framework.md) — the same law-of-total-variance split, there over network weights and propagated sensor noise, here over the task variable `ψ` of a pretraining prior; EpICL gets it in closed form instead of by sampling.
- [`machine-learning/calibration/2023-perez-lebel-grouping-loss.md`](../calibration/2023-perez-lebel-grouping-loss.md) — both papers say that per-sample (marginal) calibration certifies less than it seems; there the missing piece is variation of the true posterior within a level set, here it is covariance between rows. Recalibrating marginals fixes neither.
- [`statistics/conformal-prediction/2024-angelopoulos-conformal-foundations.md`](../../statistics/conformal-prediction/2024-angelopoulos-conformal-foundations.md) — EpICL's guarantees hold on average over the prior; conformal methods give per-dataset marginal coverage but, in their basic form, nothing for functionals of many rows. Combining them (conformalizing the sum or ATE interval built from joint draws) is an obvious next step.
- [`statistics/prediction-powered-inference/2023-angelopoulos-prediction-powered-inference.md`](../../statistics/prediction-powered-inference/2023-angelopoulos-prediction-powered-inference.md) — a different answer to "intervals for aggregate quantities from model predictions": PPI corrects with a labelled sample and needs no joint model; EpICL needs the joint model and no correction sample.
- **MuZero / model-based RL (my inference):** MuZero's value and reward heads are marginal categorical predictions per state. For planning, what matters is often a functional across states (the return along a trajectory, a comparison between two children in MCTS), and errors in the dynamics model are correlated along a rollout exactly like EpICL's similar rows. Two transferable pieces: a cheap structured head (kernel on learned latent features, exact conditioning on a replay context) that yields `σ_e` per node as an exploration bonus, and IVR-style acquisition as a criterion for which states to expand or which transitions to prioritise. The joint-vs-marginal point also suggests evaluating MuZero's uncertainty heads with joint metrics, not only per-state NLL.
- **Power grid topology control (my inference):** for tabular surrogates (line loadings or rho as a function of injections and topology), aggregate intervals over a set of lines or time steps are what a security assessment needs, and a marginal TFM would undercover them. The Bayes-risk estimator is useful to tell whether a surrogate is data-limited or noise-limited (forecast noise in Grid2Op chronics).
- **Calibration taxonomy paper:** a clean example for a "calibration of functionals / joint calibration" branch: coverage of intervals for sums and ATEs is a calibration property that marginal calibration does not imply, and the paper's own large-context undercoverage shows that joint calibration can fail independently of marginal quality.
- **RL theory:** none obvious beyond the exploration remark above.

**Check yourself**

1. A model with perfectly calibrated marginals predicts each of 100 similar rows. Why does its 90 % interval for their sum cover only about half the time, and which matrix entries does it ignore?
2. KumoL-Epi has exactly Kumo Tabular-L's marginals yet better joint NLL on 36 of 38 datasets. Explain why the copula construction leaves the marginals unchanged and what EpICL contributes.
3. Why do random Fourier features with `D = 1024` bias the epistemic variance downward, and why does this get worse, not better, as the context grows to `n ≫ D`?

<details><summary>Answers</summary>

1. `Var(Σ y_t) = Σ_t Var(y_t) + Σ_{s≠t} Cov(y_s, y_t)`. A marginal model has no covariances, so it implicitly sets the off-diagonal entries to zero. For similar rows the epistemic part of the error is shared (the unknown function is nearly the same at nearby inputs), so the off-diagonal terms are large and positive and there are 9,900 of them against 100 diagonal ones. The interval is far too narrow, giving 0.46 coverage for Kumo Tabular-L in Fig. 6. The toy example shows the same effect with two rows (0.79 instead of 0.90).
2. EpICL's joint draw `ŷ_t` has marginal CDF `F_t^Ep`, so `u_t = F_t^Ep(ŷ_t)` is uniform on `[0, 1]`, and `F_t⁻¹(u_t)` then has CDF `F_t` exactly (probability integral transform). Only the rank dependence between the `u_t` (the copula) comes from EpICL. Joint NLL improves because the base model had no dependence at all, while its marginals were already the best available.
3. With `D` features the kernel has rank `D`: the posterior is a Bayesian linear regression on `D` weights. Once `n ≫ D` those weights are pinned down by the data, so the posterior variance of the function becomes small everywhere, including far from the data, where an exact RBF kernel would revert to the prior variance. More data makes the features' posterior tighter but cannot restore the missing directions, so the epistemic part far from the data keeps shrinking.

</details>
