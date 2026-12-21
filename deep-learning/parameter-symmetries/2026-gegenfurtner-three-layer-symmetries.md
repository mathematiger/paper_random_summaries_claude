---
title: "The Symmetries of Three-Layer ReLU Networks"
authors: ["Johanna Marie Gegenfurtner", "Moritz Grillo", "Guido Montúfar"]
year: 2026
venue: "NeurIPS 2026 (poster)"
link: "https://arxiv.org/abs/2605.18319"
added: 2026-12-22
category: "deep-learning/parameter-symmetries"
tags: ["seminar-paper-masters", "parameter-symmetries", "identifiability", "relu-networks", "polyhedral-geometry", "bent-hyperplanes", "fibers", "conservation-laws", "gradient-flow", "computational-complexity", "theory"]
---

# Symmetries of three-layer ReLU networks — if the second layer never "sees" the kink of a first-layer neuron, that kink can be moved (and sometimes flipped) without changing the function

**Main reference:** [The Symmetries of Three-Layer ReLU Networks — J. M. Gegenfurtner, M. Grillo & G. Montúfar (2026), NeurIPS 2026 (poster)](https://arxiv.org/abs/2605.18319) — pure theory: 9 pages of main text, about 25 pages of appendix, no experiments and no code that I could find ([NeurIPS page](https://neurips.cc/virtual/2026/poster/150294)). Read closely: Section 5 (hiding, translation, sign flip: Definition 7, Lemma 8, Proposition 9), which needs almost no machinery, then Section 6 (Propositions 10–12 and Theorem 13, the classification). Read Section 3 for Theorem 2 only, and take the polyhedral-complex language as "the set of kinks of the function, with a slope jump attached to each facet". Section 4 (Proposition 5, Theorem 6) is the most technical part; on a first pass keep only the message "neurons that are always active can be mixed linearly". Section 7 (Proposition 16, Theorem 17) is short and worth reading. Study Figure 2 slowly with Definition 7 next to it: orange = first-layer hyperplanes, blue = the bent hyperplane of the second layer. Skim Appendix C; read Appendix G for the hardness results. Numbering follows arXiv v1.

**Further reading:**
- [Hidden Symmetries of ReLU Networks — E. Grigsby, K. Lindsey & D. Rolnick (2023), ICML 2023](https://arxiv.org/abs/2306.06179) — the predecessor: networks with no layer narrower than the input have *some* parameters without hidden symmetries, plus a list of mechanisms that create them. The present paper gives a complete list, but for the opposite width regime.
- [Reverse-Engineering Deep ReLU Networks — D. Rolnick & K. Kording (2020), ICML 2020](https://arxiv.org/abs/1910.00744) — the constructive side: recover weights from queries by tracing the kinks. Explains why "the kink is visible" is the central notion.
- [Notes on the Symmetries of 2-Layer ReLU-Networks — H. Petzka, M. Trimmel & C. Sminchisescu (2020), NLDL 2020](https://doi.org/10.7557/18.5150) — the one-hidden-layer case; the best warm-up, only 6 pages.
- [Complete Identification of Deep ReLU Networks through Łukasiewicz Logic — Y. Zhang & H. Bölcskei (2026), arXiv](https://arxiv.org/abs/2602.00266) — counterpoint: claims a complete characterisation at *any* depth, on a bounded input box, as "one network is derivable from the other by logical axioms". More general, but a derivation system rather than an explicit parametrisation of the set of equivalent weights. The paper reviewed here does not appear to cite it.

**Why this matters** — Different weights can compute the same function. The obvious reasons are reordering neurons and rescaling a neuron's input by `c > 0` and its output by `1/c`. For one hidden layer it is well understood what else can happen; for deeper networks there were existence results and lists of mechanisms, but no complete picture. This paper supplies one for two hidden ReLU layers with a first layer no wider than the input. The answer is short: besides always-active and always-dead neurons, the only new effect is *hiding*, where the second layer switches off everything on the far side of a first-layer kink. The transferable lesson is that depth creates new symmetries by discarding information: whatever a later layer never looks at is free to change. A second lesson is that you cannot find such symmetries by inspecting layers in pairs.

**Core ideas**

*Setup and naming.* "Three-layer" counts affine maps, so there are **two hidden ReLU layers**:

```
z(x) = W1 x + b1              first-layer pre-activations,  W1: n1 × d
u(x) = W2 [z(x)]+ + b2        second-layer pre-activations, W2: n2 × n1
f(x) = W3 [u(x)]+ + b3        output (affine),              W3: m × n2
[v]+ = max(v, 0) entrywise

fiber       S(θ) = { η : f_η = f_θ }                  all weights of the same architecture giving the same function
θ ~ η       η arises from θ by neuron permutations and positive rescalings  (the trivial symmetries)
identifiable:  f_η = f_θ  implies  η ~ θ              the fiber contains nothing but the trivial symmetries
bottleneck:    n1 ≤ d
```

*Why the bottleneck assumption.* If `n1 ≤ d` and `W1` has full rank, `z(x)` takes every value in `R^n1`, so `[z(x)]+` covers the whole non-negative orthant. The second layer can then be analysed on one simple set, and every sign pattern of `z` occurs for some input. With `n1 > d` the image is a complicated union of polyhedra and the argument breaks.

*Why "generic".* All results hold for generic parameters: outside a small exceptional set (the generic set is open and dense) where weights satisfy accidental algebraic relations or hyperplanes meet in non-typical ways. A trained network with exactly tied, zero or proportional weights is not covered.

*Kinks as fingerprints (Theorem 2).* A ReLU network is piecewise linear. First-layer neuron `j` bends the function along the hyperplane `H_j = {x : z_j(x) = 0}`; second-layer neurons bend it along hyperplanes that are themselves bent where they cross some `H_j`. Equal functions have equal kinks, so visible kinks pin down weights. Theorem 2 gives the test: if some point of `H_j` has a second-layer pre-activation `u_i(x) > 0`, then `H_j` must also be a first-layer hyperplane of every generic equivalent network. If this holds for all `j`, the first layers agree up to the trivial symmetries. New symmetries therefore need a kink on which the whole second layer is off.

*Hiding (Definition 7).* Second-layer neuron `i` hides first-layer neuron `j` if

```
W2[i,j] > 0,     W2[i,k] ≤ 0 for all k ≠ j,     b2[i] ≤ 0
```

and the parameter hides `j` if every `i` does. The pattern says: only neuron `j` can push `u_i` above zero. When `z_j ≤ 0` nothing does, so `u_i ≤ 0` for all `i`, the output is the constant `b3`, and the kink at `z_j = 0` lies inside that flat zone. Nobody can see where it is.

*Continuous symmetry: translation (Lemma 8).* If `j` is hidden, shift its kink and undo the shift one layer later:

```
b1[j]  →  b1[j] + t
b2     →  b2 − t · W2[:, j]            allowed for   t ≥ max_i  b2[i] / W2[i,j]      (a number ≤ 0)
```

Where neuron `j` is active before and after, the two changes cancel in `u`. Where it is inactive, `u ≤ 0` in both versions. The bound on `t` is exactly the condition that the new `b2` stays non-positive, i.e. that the kink does not slide out of the flat zone. The result is a half-line of equivalent weights, unbounded in one direction.

*Discrete symmetry: sign flips, only for n2 = 1 (Proposition 9).* Normalise so that the single row of `W2` has entries ±1. For any subset `I` of the other first-layer neurons:

```
row k of [W1, b1]  →  − row k                               for k in I
row j of [W1, b1]  →  row j − Σ_{k in I} row k
layers 2 and 3 unchanged
```

*A two-line proof (my derivation, not the paper's).* The paper checks activation cases. For `n2 = 1` with entries ±1 one can instead write, using `[z_k]+ = max(z_k, 0)`,

```
f = b3 + W3 · [ z_j − Σ_{k≠j} [z_k]+ + b2 ]+
  = b3 + W3 · [ min over subsets S of ( z_j + b2 − Σ_{k in S} z_k ) ]+
```

The function is a clipped minimum of `2^(n1−1)` affine functions. `z_j` is merely the member with `S = ∅`. A flip with set `I` renames the member `S = I` as the new "base" one, and the list as a whole stays the same. Translation is visible too: only the sum `z_j + b2` appears. This also explains why flips need `n2 = 1`: the compensation for row `j` is `|W2[i,k]| / W2[i,j]` times row `k`, a ratio that must be the same for all `i`. Two generic rows have different ratios. The paper's geometric version is that with `n2 ≥ 2` there are at least two parallel facets, which fix the direction of the hidden hyperplane.

*That is the complete list (Propositions 10–12).* Up to the trivial symmetries, and after removing dead second-layer neurons:

| Case | First layer | What remains free |
|---|---|---|
| no first-layer neuron hidden (Prop. 10) | fixed | only what the one-hidden-layer map `[z]+ → f` allows on the orthant (Prop. 5) |
| `j` hidden, `n2 ≥ 2` (Prop. 11) | fixed except `b1[j]` | the translation half-line |
| `j` hidden, `n2 = 1` (Prop. 12) | `2^(n1−1)` flipped versions | one translation half-line per flipped version |

*The one-hidden-layer building block (Proposition 5, Theorem 6).* On the orthant, a second-layer neuron with only positive entries in `[W2, b2]` is always active, i.e. linear. Its bias can move into the next layer (`b2[i] + s`, `b3 − s·W3[:, i]`), and several linear neurons can be mixed by an invertible matrix as long as they stay positive. Reversing the orientation of a normal neuron is also possible, since `[v]+ = v + [−v]+`, but the extra linear term `v` must be absorbed by the linear neurons. With `n2 − k` linear neurons, the continuous part has dimension `(n2 − k)²` in three of the four cases of Theorem 6.

*The classification in one glance (Theorem 13).* For `d ≥ n1 ≥ 2` and generic `θ`, look only at the signs of the matrix `[W2, b2]`. The network is **non**-identifiable exactly if

```
(1) some row is all negative         → dead neuron: its weights do not matter
(2) some row is all positive         → always-active neuron: it can be shifted / mixed
(3) for some j, column j is positive and everything else is negative   → j is hidden
```

Condition (3) concerns the whole matrix: one second-layer neuron that sees the kink is enough to pin it down. `W1` and `W3` play no role in the test.

*How common is this? (Corollary 15).* Because only signs matter, the volume fraction in a ball is a counting problem. The paper gives

```
1 − n2·2^(−n1) − n1·2^(−n2·n1)   ≤   fraction identifiable   ≤   (1 − 2^(−(n1+1)))^n2
```

The bounds are looser than necessary. The three events can be counted exactly (my calculation; (3) excludes (1) and (2) when `n1 ≥ 2`):

```
fraction identifiable = (1 − 2^(−n1))^n2  −  n1 · 2^(−n2·(n1+1))

(n1, n2)      lower bound    exact     upper bound
(2, 1)         0.250         0.500      0.875
(4, 4)         0.750         0.773      0.881
(8, 8)         0.969         0.969      0.985
(8, 256)       0.000         0.367      0.606
(4, 64)       −3.0           0.016      0.131
```

Hiding is thus a small-width effect: for (8, 8) its probability is about `8·2^(−72)`. In wider second layers the loss of identifiability comes almost entirely from dead and always-active neurons.

*Deciding equivalence (Proposition 14, Appendix G).* For generic bottleneck parameters there is a polynomial-time test for `f_θ = f_η`: drop dead neurons, match first-layer hyperplanes, then either compare the induced one-hidden-layer maps or solve for the single scalar `t` (and, for `n2 = 1`, read `I` off the orientations). No exponent is given and nothing is implemented. Without the bottleneck assumption the problem is coNP-hard, and it is also coNP-hard for bottleneck networks if genericity is dropped. So both assumptions matter for tractability, not just for the proof.

*Symmetries are not local (Proposition 16).* There are deeper networks in which layers 1–2 and layers 2–3 are each identifiable as pairs, while the composition of all three is not. The construction makes the image of the first two layers bounded, so that the third ReLU is always active on it and acts linearly. Checking pairs of layers therefore cannot certify a deep network.

*Not every symmetry gives a conservation law (Theorem 17, Appendix F).* Rescaling symmetries are known to give quantities that stay constant under gradient flow. Theorem 17 adds one for linear neurons `J` in layer `ℓ`, valid while they stay linear:

```
W^(ℓ+1)[:,J]ᵀ W^(ℓ+1)[:,J]  −  W^(ℓ)[J] W^(ℓ)[J]ᵀ  −  b^(ℓ)[J] b^(ℓ)[J]ᵀ  =  const       (J in layer ℓ; my index shift)
```

Translation gives none. A conserved `C` would need a gradient along the symmetry direction, so `∂C/∂b2[i] = −W2[i,j]` and `∂C/∂W2[i,j] = 0`; the mixed second derivatives would then be `−1` and `0`, a contradiction. A symmetry of the function is not automatically a constraint on training.

Caveats I would flag:
- *Scope.* The title says "three-layer ReLU networks", the complete result covers `n1 ≤ d` and generic weights. Typical over-parameterised networks (`n1 > d`) are outside it; the authors say so.
- *Exact equality on all of `R^d`.* Real data covers a bounded region. A kink outside the data is hidden in practice as well, so practical redundancy is larger than this theory counts (my inference).
- *Random is not trained.* Corollary 15 measures volume in a ball, i.e. roughly random initialisation. The paper has no measurement of how often trained networks hide neurons, although Theorem 13 makes that a simple sign check.
- *Concurrent work.* Zhang & Bölcskei (above) claim completeness at any depth; a comparison of the two descriptions is missing.
- *Basis of this review.* Written from extracted text of the arXiv HTML and PDF; the appendix proofs were not verified line by line. The translation, the flips and the counting formula were checked numerically.

**A small example**

Computed with numpy; "max. difference" is over 400,000 random inputs in `[−6, 6]²`. Take `d = n1 = 2`, `n2 = m = 1`:

```
W1 = I,  b1 = (0, 0),   W2 = (1, −1),  b2 = −1,   W3 = 2,  b3 = 0.5
f(x) = 0.5 + 2·[ [x1]+ − [x2]+ − 1 ]+  =  0.5 + 2·[ min(x1 − 1, x1 − x2 − 1) ]+
```

The signs of `[W2, b2]` are `(+, −, −)`, so neuron 1 is hidden. The allowed shifts are `t ≥ −1/1 = −1`.

```
variant                              row 1 of [W1,b1]   row 2 of [W1,b1]   b2      max. difference to f
original                             ( 1, 0 | 0)        (0,  1 | 0)        −1      —
translation t = 2                    ( 1, 0 | 2)        (0,  1 | 0)        −3      0
translation t = −1   (boundary)      ( 1, 0 | −1)       (0,  1 | 0)         0      0
translation t = −1.5 (not allowed)   ( 1, 0 | −1.5)     (0,  1 | 0)         0.5    1.0
flip of neuron 2                     ( 1, −1 | 0)       (0, −1 | 0)        −1      ~1e−15
flip without correcting row 1        ( 1, 0 | 0)        (0, −1 | 0)        −1      10.0
```

At `x = (3, −1)` the original network has hidden activations `(3, 0)` and the flipped one `(4, 1)`. Both give `u = 2` and `f = 4.5`: same function, different internal representation.

Two checks that the conditions matter. With `b2 = +1` neuron 1 is no longer hidden, and both the shift `t = 2` and the flip change the function (max. difference 2.0). With a second row `(1, −2 | −0.5)` in `[W2, b2]`, i.e. `n2 = 2`, translation still works (difference 0) but the flip fails (5.5), as Proposition 11 predicts. If the second row is `(2, −2 | −0.5)`, proportional to the first in its weights, the flip works again: that is a non-generic parameter with more symmetry than the theorem lists.

**How it connects**

- *Seminar paper (Master's).* Suitable for a Master's seminar. Prerequisites: linear algebra, ReLU networks, and willingness to read geometric definitions. Suggested scope for one talk: Definition 7, Lemma 8, Proposition 9, Theorem 13 and the example above; Theorem 2 as a picture; leave out Theorem 6 and Appendix C. Possible own contribution, about one day: implement the sign check of Theorem 13 and measure how often small networks hide neurons before and after training. More ambitious: compare with the Łukasiewicz-logic characterisation, or turn the three cases of Proposition 14 into code.
- [A Fix for Softmax and Cross-Entropy](../numerical-stability/2026-barron-softmax-fix.md) — a loose link: softmax also has a direction in which its inputs can move without any change in output (adding a constant to all logits).
- *MuZero / model-based RL:* an analogy, not a result. A learned latent state is only constrained through what later networks read from it, and "what a later layer ignores is free to change" is the same principle. Hence latent states or weights of two runs should not be compared coordinate by coordinate. The theorems themselves do not cover residual or normalised networks.
- *Power grid topology control, calibration:* None obvious.

**Check yourself**

1. A second-layer matrix `[W2, b2]` has two rows with signs `(+, −, −)` and `(+, −, +)`, where the last sign is the bias. Is first-layer neuron 1 hidden by the parameter? Is the (generic, bottleneck) network identifiable?
2. The translation shifts can go to `+∞` but not to `−∞`. What goes wrong geometrically below the bound, and why is there no problem in the other direction?
3. Somebody checks every pair of consecutive layers of a deep ReLU network, finds each pair identifiable, and concludes that the network is identifiable. Why is this wrong, and which property of the individual checks fails to carry over?

<details><summary>Answers</summary>

1. Row 1 hides neuron 1, row 2 does not, because its positive bias keeps `u_2 > 0` near inputs where all first-layer neurons are off. So part of the kink `z_1 = 0` is visible through the second neuron, and Theorem 2 pins it down. No row is all negative or all positive, and condition (3) needs all rows to have the hiding pattern, so by Theorem 13 the network is identifiable.
2. The kink may move only inside the region where the whole second layer is off. Below the bound some entry of the new `b2` becomes positive, so that neuron switches on where the output used to be constant (in the example `t = −1.5` raises the flat value from 0.5 to 1.5). In the other direction the kink moves deeper into the flat zone, the new `b2` becomes more negative, and the zone never ends.
3. Identifiability of a pair is judged on all inputs to that pair. Inside the network, the later pair only receives the image of the earlier layers, which can be much smaller. If that image is bounded, a neuron that switches on and off on the full space may be always active on the inputs it actually gets, and then it can be mixed linearly with others. The pairwise check assumes kinks that are never reached (Proposition 16).

</details>
