---
title: "Divide et Calibra: Multiclass Local Calibration via Vector Quantization"
authors: ["Cesare Barbera", "Lorenzo Perini", "Giovanni De Toni", "Andrea Passerini", "Andrea Pugnana"]
year: 2026
venue: "NeurIPS 2026 (arXiv v1 May 2026, v2 Oct 2026; this review is based on v2)"
link: "https://arxiv.org/abs/2605.21060"
added: 2026-12-21
category: "machine-learning/calibration"
tags: ["calibration", "local-calibration", "multiclass-calibration", "vector-quantization", "product-quantization", "dirichlet-calibration", "post-hoc-calibration", "parameter-sharing", "proximity-bias", "kernel-calibration-error"]
---

# Divide et Calibra — give every region of feature space its own calibration map, but build the maps from a small set of shared per-codeword vectors so that empty regions still get one

**Main reference:** [Divide et Calibra: Multiclass Local Calibration via Vector Quantization — C. Barbera, L. Perini, G. De Toni, A. Passerini & A. Pugnana (2026), NeurIPS 2026](https://arxiv.org/abs/2605.21060) — 10 pages of main text, 42 with appendix, then the checklist. Read closely: Section 3.2 (Proposition 2, the indexed parameterization in Eqs. 9–10, and the two sentences after Eq. 10 about `σ² = 1`, which matter more than they look) and Algorithm 1 in Appendix D.5. Read Appendix B (metric definitions, Eqs. 120–122) *before* any results table, because the headline numbers are all in a kernel metric with bandwidth `γ = 10`. Then read slowly: Table 6 (all methods, ResNet), Table 14 (fine-tuned head vs VQ), Table 16 (non-learned codebooks) and Table 17 (LCE as a function of `γ`). Skim Section 3.1 (standard product quantization) and the proofs in A.4–A.5 (Taylor expansion plus Schur complements), but read the assumption list A.3. Get v2: the fine-tuning, partition and bandwidth studies (C.10–C.12) are the most informative part of the appendix. Code: [Cesbar99/Divide-et-Calibra](https://github.com/Cesbar99/Divide-et-Calibra) (no checkpoints or features included; I read commit `fea2411`).

**Further reading:**
- [Multiclass Local Calibration with the Jensen-Shannon Distance — C. Barbera et al. (2026), AISTATS 2026](https://arxiv.org/abs/2510.26566) — the direct predecessor by the same group. It supplies the multiclass LCE/MLCE metrics, the data splits, and the strongest local baseline (Local Nets, LN).
- [Beyond temperature scaling: Obtaining well-calibrated multiclass probabilities with Dirichlet calibration — M. Kull et al. (2019), NeurIPS 2019](https://arxiv.org/abs/1910.12656) — the global map that is made region-dependent here; Proposition 2 is its argument conditioned on a cell.
- [Structured Matrix Scaling for Multi-Class Calibration — E. Berta, D. Holzmüller, M. I. Jordan & F. Bach (2026), AISTATS 2026](https://arxiv.org/abs/2511.03685) — the counterpoint: stay global, regularise a full matrix well. It is the strongest global baseline here (SM), with a lower global calibration error (ECCE) than VQ on two of the three ResNet datasets and a tie on the third.
- [Proximity-Informed Calibration for Deep Neural Networks — M. Xiong et al. (2023), NeurIPS 2023](https://arxiv.org/abs/2306.04590) — documents proximity bias (overconfidence in sparse regions) over 504 ImageNet models; the motivation for the whole line, and the ProCal baseline (PC).

**Why this matters** — A global calibration map (temperature, Dirichlet, matrix scaling) is stable but applies the same correction everywhere. A local map can fix a region that is systematically overconfident, but needs data in that region, and in a 2048-dimensional feature space almost every region is empty. The paper's answer is a parameterization trick: cut the feature vector into slots, quantize each slot with a shared codebook, and let each *codeword*, not each *region*, own calibration parameters. A region's map is assembled from the codewords it contains. The transferable lesson is this change of statistical unit: the relevant sample size becomes how often a codeword occurs, not how often a combination of codewords occurs. The second lesson is about evaluation: a local calibration number is only meaningful together with the space and bandwidth of its kernel, and here that turns out to be a real problem.

**Core ideas**

*Setup.* A trained classifier with frozen encoder `E`, a calibration set `D_cal` of size `N`, and `K` classes. The method may use the features `z = E(x)`, not just the predicted probabilities, and it *replaces* the classification head. So it is not a pure post-hoc map on scores: accuracy can change.

*Divide: product quantization.* Split the feature vector into `w` contiguous slots and quantize each one with the same codebook.

```
z = (z^(1), ..., z^(w)),   z^(i) ∈ R^d,   dim(z) = w·d       (ResNet: 2048 = 64 · 32)
codebook  C = {c_1, ..., c_|C|} ⊂ R^d                         (default |C| = 64)
s(i) = argmin_j ‖z^(i) − c_j‖_2                               index of slot i
q_s  = (c_s(1), ..., c_s(w))                                  quantized feature
```

Proposition 1 says that slot-wise nearest neighbours give the nearest point among all `|C|^w` concatenations, because the squared distance is a sum over slots. So the index tuple `s` names a Voronoi cell `V` of the full space. With the defaults there are `64^64 ≈ 10^115.6` cells. "Region" should therefore not be read as "group of samples": in my simulation below (8000 synthetic points, default sizes) every sample had its own cell. All pooling has to come from the parameterization.

*Calibra: a Dirichlet map per cell.* Following Kull et al., assume `p̂ | (y = j, V) ~ Dir(α^(j,V))`. Bayes' rule gives a map that is linear in `log p̂`:

```
log P(y = j | p̂, V) = β_{j,V} + ω_{j,V}ᵀ log p̂ + const
ω_{j,V} = α^(j,V) − 1
β_{j,V} = log π_{j|V} − log Beta(α^(j,V))        Beta = multivariate Beta function, π = class prior
```

This is matrix scaling on log-probabilities with a cell-specific matrix and bias. The authors are open about the generative story being a motivation only: the scores `p̂` come from a head acting on `q_s`, so they are *constant within a cell* and cannot follow a Dirichlet there. The family is fitted discriminatively.

*The indexed parameterization trick.* One free matrix per cell is hopeless. Instead, attach two `K`-vectors to every codeword `k`, a receiver `a_k` and a sender `b_k`, and reuse the quantization indices to look them up:

```
A(V) = [a_s(1), ..., a_s(w)]ᵀ,   B(V) = [b_s(1), ..., b_s(w)]ᵀ        both w × K
α(V) = φ( A(V)ᵀ diag(σ²) B(V) ) + I  =  φ( Σ_i σ_i² a_s(i) b_s(i)ᵀ ) + I        K × K
```

`φ` is softplus (positivity), `σ² ∈ R^w` are optional slot weights, and column `j` of `α(V)` is `α^(j,V)`. The `+ I` lets the map start at the identity: `A, B` are initialised so that `φ(·) = 1` everywhere, hence `α − 1 = I` and the output equals `p̂`. Each slot contributes a rank-1 matrix, so a cell with an unseen combination of well-known codewords still gets a sensible map. Parameters: `2|C|K + K + w` instead of `(K² + K)|C|^w`.

*What locality really means in the experiments.* All main results fix `σ² = 1` to avoid overfitting. Then

```
α(V) = φ( Σ_k n_k(s) · a_k b_kᵀ ) + I,        n_k(s) = number of slots assigned to codeword k
```

The calibration map depends only on codeword *counts*, not on which slot holds which codeword. The paper says this in one sentence. My reading of the consequence: the calibrator in the experiments is a bag-of-codewords model, i.e. a matrix-scaling map whose matrix is a (softplus of a) linear function of a 64-bin histogram. The Voronoi geometry of Section 3.1 enters only through the new head, which does see slot positions. The distinct maps drop from `10^115.6` to `10^37.1`, which is still plenty, but the "each cell has its own map" picture is not literal.

*Parameter count in perspective* (my arithmetic). The saving is relative to an impossible per-cell model. Against plain Dirichlet calibration (`K² + K`), stage 2 is larger: 1290 vs 110 for CIFAR-10 and 12 900 vs 10 100 for CIFAR-100. The re-trained linear head adds about 20 500 (CIFAR-10) or 204 900 (CIFAR-100) more.

*Training (Algorithm 1), both stages on the same `D_cal`:*

```
Stage 1  (quantization-aware head; encoder frozen)
  z = E(x);  s = assign(z, C);  q = C[s];  p_VQ = softmax(linear(q))
  head  <- Adam step on CE(p_VQ, y)             lr 1e-3
  C     <- EMA update towards assigned slots     decay 0.99, init from random calibration slots
Stage 2  (C and head frozen)
  α = φ(A[s]ᵀ diag(σ²) B[s]) + I
  p_cal = softmax( β + (α − 1)ᵀ log p_VQ )
  A, B, π <- Adam step on CE(p_cal, y)           lr 1e-3, weight decay 1e-3
```

10 % of `D_cal` is held out for early stopping. Stage 2 is fitted on scores that the stage-1 head produced for its own training points, so it sees slightly optimistic inputs. The paper does not discuss this; cross-fitting would be the clean fix (my remark). One mismatch with the code: there `log Beta` is computed from `φ(·)` *without* the `+ I`, while the linear part includes it, so the released bias is not exactly Eq. 7.

*Theory: what is and is not shown.* Theorem 1 is standard M-estimation: under smoothness, a positive definite Hessian and approximate stationarity (A1–A5), `‖θ̂ − θ*‖ = O_p(N^(-1/2)) + O_p(ε_N)`. Theorem 2 adds weak coupling between codeword blocks (A6–A9) and gets, for a codeword with `p_k` expected occurrences per sample,

```
‖π̂_k − π*_k‖ = O_p( 1/√(N p_k) + 1/√N + ε_N/p_k )
Corollary 1:  ‖α̂(V) − α(V)*‖_F = O_p( Σ_i σ_i² [ 1/√(N p_s(i)) + 1/√N + ε_N/p_s(i) ] )
```

No term contains the number of samples in cell `V`. That is the formal version of the trick. Limits to keep in mind:
- `θ*` is the best parameter *within the family*. The bound controls estimation error only; nothing says the best bag-of-codewords map is locally calibrated. The approximation error is the price of sharing and is not quantified.
- The interesting content sits in the assumptions. A6–A7 postulate that codeword blocks do not compensate for each other. The bilinear form has an exact rescaling symmetry `(a_k, b_k) → (t a_k, b_k/t)`, so the Hessian is singular unless a normalisation is fixed; the paper does fix one for the theory and relies on weight decay in practice.
- `C` and the head are treated as given, although they are learned from the same `D_cal`.

*Metrics (Appendix B).* For each class `k`, split test points into 15 equal-width bins of `p̂_k`. Within a bin, smooth the signed residual with a Gaussian kernel in feature space:

```
r_k(i) = Σ_{j in bin(i)} κ_γ(x_i, x_j) (p̂_jk − y_jk) / Σ_{j in bin(i)} κ_γ(x_i, x_j)
κ_γ(x_i, x_j) = exp( −‖u_i − u_j‖² / (2γ²) )        u = 50-dimensional PCA feature, γ = 10
LCE  = average over points and classes of |r_k(i)|     MLCE = worst point per class, averaged over classes
```

Two limits help reading every table. For `γ → 0` only the point itself counts, so LCE is the mean of `|p̂ − y|`, a sharpness/accuracy number. For `γ → ∞` it becomes ordinary classwise binned ECE. The kernel, the 50-d space and the class averaging above are taken from the code (which also weights classes by frequency and skips very small bins). The paper specifies neither the kernel nor the space, and writes MLCE as one maximum over all points.

*Results (5 seeds, `w = |C| = 64`).* ResNet, Table 6:

```
              LCE                       MLCE              ECCE            NLL
              VQ     LN     SM          VQ     LN         VQ     SM       VQ     LN     SM     best
CIFAR-10     .0059  .0079  .0102       .560   .628       .0013  .0008    .348   .347   .333   .332 (DC)
CIFAR-100    .0017  .0024  .0031       .293   .702       .0008  .0008   1.208  1.125  1.225  1.125 (LN)
TissueMNIST  .0083  .0208  .0278       .698   .693       .0017  .0008   1.028  1.021  1.049  1.016 (KC)
```

- LCE drops by about 25 %, 29 % and 60 % against LN, the runner-up. MLCE is best on both CIFARs and second on Tissue. On tabular Weather data, VQ has LCE .0053 against .0101 for KCal, but a worse MLCE (.178 vs .100).
- On NLL, the only proper score reported, VQ is never the best with a ResNet.
- Across backbones: with ConvNeXt the ranking is similar. With ViT the gain mostly disappears on CIFAR (LCE .0016, tied with DC; .0012 vs .0011 for SM and isotonic regression), and the new head costs accuracy: CIFAR-100 falls from .816 uncalibrated to .773, and NLL rises from .768 to .838. The text calls this a slight decrease.
- Out of distribution (Weather), LN and KCal beat VQ on LCE (.0089, .0108 vs .0144). VQ still beats all global methods.
- `w` matters (best at 32–64, worse at 16 and 256), `|C|` hardly does. Notice that accuracy and NLL keep improving up to `w = 256` while LCE gets worse.

*Where does the gain come from? (Tables 3, 14, 15, 16.)*
- Quantization plus a new head, *without* any calibration stage (VQ-NC), already gives LCE .0065 on CIFAR-10. Adding a global Dirichlet map gives .0062, the bilinear map .0059. The indexed parameterization, the paper's main idea, is the small last step for LCE. It helps more on ECCE (.0022 → .0014 → .0013).
- Fine-tuning the head on unquantized features (FT) is much worse on LCE (.0107) but *better on NLL and accuracy on all three datasets* (NLL .317 vs .348, 1.173 vs 1.208, .990 vs 1.028). On CIFAR-10 and Tissue, FT has the best NLL of any method in the paper.
- Random Gaussian codewords fail (LCE .0121, .0026, .0342); codewords sampled from real features come close to learned ones (.0066, .0022, .0093). So the partition must follow the data, but learning it is a refinement.
- Permuting features before slotting changes nothing. Contiguous slots carry no meaning, as expected.

*Caveat 1: the methods are not measured in the same kernel space (from the code, not stated in the paper).* LCE and MLCE depend on `u`, and the released pipeline uses a different `u` per method family:

```
global baselines (TS, PS, IR, DC, SM, PC)   PCA of the original features z
Local Nets                                   the network's own learned 50-d embedding
VQ, VQ-NC, VQ-DC                             a new PCA fitted on the QUANTIZED features q_s
FT ablation                                  PCA of the original features z
```

(`competitors.py` exports `init_pca`; `cal_trainer.py` exports `means`; `VQCAL_trainer.py` exports `z_q`, which `quantize.py` sends through a fresh PCA; the fine-tune branch in `VQCAL_LBFGS_trainer.py` exports `z`.) Quantization changes the correlation structure: part of the variance becomes quantization noise spread over all dimensions, so the top 50 principal components can carry less of it and points end up closer together. A fixed `γ = 10` then averages over many more neighbours (my explanation of the mechanism, checked on synthetic data only). More averaging means smaller LCE, whatever the predictor. The toy experiment below shows that this can produce a large gap for *identical* predictions. Table 17 has the signature one would expect: on CIFAR-10 VQ equals SM at `γ = 1` (.0316 both) and is slightly worse at `γ = 100` (.0039 vs .0037), with the advantage only in between.

What this does and does not imply. It does not show that the gains are an artefact. Random codebooks also live in a quantized space and still score badly, so the space change alone is not sufficient, and I cannot rerun the real experiment because features and checkpoints are not released. The published numbers may also come from a different code state. But the size of the LCE/MLCE gains, the VQ-vs-FT comparison and the density plots (Figure 3, whose effective sample sizes use the same kernels) cannot be taken at face value until all methods are scored on the original PCA features. That is a one-line change for the authors. ECCE, ECE, NLL and accuracy are not affected.

*Caveat 2: LCE improves while NLL gets worse.* FT vs VQ shows it cleanly. Quantization discards feature information, which makes predictions coarser. A calibration metric does not charge for lost resolution, NLL does. If a decision uses the full probability vector, I would look at NLL first.

*Caveat 3: reporting.* Tissue numbers differ between Table 3 and Table 6 for the same setting (VQ MLCE .576 vs .698; DC LCE .0284 vs .0322; uncalibrated LCE .0739 vs .1031) without explanation. With the Table 6 value, VQ would have the *worst* MLCE of its own three variants on Tissue. The ViT paragraph says VQ has the lowest LCE on all datasets and, in the same sentence, second-best on CIFAR-100.

**A small example**

Computed with short NumPy/scikit-learn scripts.

*Part 1: assembling a map.* `K = 3`, three codewords, `w = 3` slots, `σ² = 1`, uniform prior, head output `p̂ = (0.7, 0.2, 0.1)`. Codewords 0 and 2 keep their initial parameters. Codeword 1 has learned that class 0 is over-predicted: `a_1 = (−0.6, 0.5, 0.5)`, `b_1 = (1.0, 0.2, 0.2)`.

```
index tuple s    count of codeword 1    calibrated p
(0, 0, 2)        0                      (0.700, 0.200, 0.100)     identity
(0, 1, 2)        1                      (0.665, 0.223, 0.112)
(2, 1, 0)        1                      (0.665, 0.223, 0.112)     same counts, same map
(1, 1, 0)        2                      (0.601, 0.266, 0.133)
(1, 1, 1)        3                      (0.526, 0.316, 0.158)

with σ² = (1, 1, 2):   (0, 1, 2) -> (0.648, 0.234, 0.117)     (0, 2, 1) -> (0.563, 0.291, 0.146)
```

The correction grows with the number of slots that vote for it. The tuple `(1, 1, 1)` may never occur in the calibration data; its map still follows from what codeword 1 learned elsewhere. Rows 2 and 3 show the order invariance at `σ² = 1`; distinct slot weights break it.

*Part 2: same predictions, two kernel spaces.* Synthetic 10-class data with 2048 ReLU features driven by a 40-dimensional latent, 8000 calibration and 8000 test points, one overconfident linear classifier (accuracy 0.59). Codebook with 64 codewords on 64 slots, by k-means. The predictions are held fixed. Only the space for the kernel changes: PCA-50 of `z`, or PCA-50 of the quantized `q_s`, both standardised as in the released code. Mean over 3 seeds:

```
                    PCA of z                         PCA of quantized z
γ          LCE     MLCE    median ESS        LCE     MLCE    median ESS
1         .1174    .995         1.0         .1174    .995         1.0
7         .1174    .994         1.0         .0509    .675         265
10        .1095    .958         1.3         .0222    .279        3882
100       .0206    .180        5214         .0206    .179        5217

mean distance between two points:   49.5 (z)     24.4 (quantized)
```

At `γ = 10` the same classifier looks five times better locally calibrated in the quantized space. At both extremes of `γ` the two spaces agree. The *direction* is the point; the size depends on my synthetic features and does not transfer to CIFAR.

**How it connects**

- [Grouping loss (Perez-Lebel et al., 2023)](2023-perez-lebel-grouping-loss.md) is the theory behind "local" calibration: variation of the true posterior inside a score level set, which no score-only map can remove. A feature-dependent map like this one can. Their estimator also partitions feature space and compares region means within score bins, but it debiases for region size and gives a lower bound. Reporting grouping loss next to LCE, on a *fixed* partition, would answer Caveat 1 and Caveat 2 together.
- [Fit-on-the-test view (Kängsepp et al., 2025)](2025-kangsepp-fit-on-the-test.md) treats the bin count of ECE as a model-selection problem. The bandwidth `γ` and the kernel space are the same kind of choice for LCE, and here they are fixed by convention (`γ = 10`).
- [Truthful calibration errors (Lu et al., 2026)](2026-lu-truthful-calibration.md): pooling more samples lowers an absolute-value calibration error without better predictions. That is the mechanism in Part 2, with kernel neighbours instead of bins.
- *Calibration taxonomy paper.* Local calibration adds an axis: calibration conditional on `(p̂, neighbourhood of x)`. This paper is a good example for two entries, "discrete, learned partition with shared parameters" on the method side, and "the metric is only defined relative to a representation and a bandwidth" on the evaluation side. The second point deserves an explicit warning in a taxonomy.
- *MuZero / model-based RL.* The trick suits categorical value and reward heads: latent states in sparsely visited regions are where those heads are likely to be miscalibrated, and codeword counts would give them a correction. My inference, with a catch: the calibration theory assumes i.i.d. labels, while value targets are bootstrapped and policy-dependent.
- *Power grid topology control (Grid2Op/L2RPN, PPtopogym).* There the regions are known already (substation, topology, load level), so there is no need to learn a codebook. Per-factor corrections that add up across factors are the same compositional idea with interpretable factors, and an unseen combination of topology and load level still gets a map.
- *A simpler version to try first (my suggestion, untested here).* Fit one regularised multinomial logistic regression on `[log p̂, codeword or cluster counts]`, or one temperature per k-means cluster shrunk towards the global temperature. Both share strength across regions and keep the original head, and the first is a convex problem. Compare on NLL plus LCE in the original feature space. If the bilinear model does not beat that, it is not needed.

**Check yourself**

1. A test point falls in a cell that contains no calibration sample. Why can its map still be well estimated, and which kind of error does the theory leave open?
2. With `σ² = 1`, two inputs have the same codewords in different slots. Do they receive the same calibration matrix? Do they receive the same calibrated probabilities?
3. Two classifiers output identical probabilities on the test set, yet one gets a much lower LCE. How is that possible, and what would you fix before comparing two methods by LCE?

<details><summary>Answers</summary>

1. The map is a sum of rank-1 terms owned by codewords. Each codeword is estimated from all its occurrences in all cells, so the error depends on codeword frequency (Corollary 1), not on the cell's sample count. The bound is relative to the best parameter within the family. It leaves open the approximation error, i.e. whether the true correction for that cell is close to a sum of codeword contributions. If a region's miscalibration comes from an interaction between codewords, sharing gives a precise estimate of the wrong map.
2. The same matrix `α` and the same bias, because both depend only on codeword counts. The calibrated probabilities can still differ: the input `p̂` comes from a linear head on the concatenated quantized features, which has separate weights per slot and therefore sees the order.
3. LCE averages residuals over neighbours defined by a feature space and a bandwidth. If the two evaluations use different features, distances differ, and at a fixed bandwidth the space with smaller distances averages over more points, which cancels more noise and lowers the absolute value. Fix one representation that no method can influence (e.g. the original encoder features), one bandwidth or better a range of bandwidths, and report the effective sample size and a proper score alongside.

</details>
