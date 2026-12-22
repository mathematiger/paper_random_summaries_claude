---
title: "<full paper title>"
authors: ["<First Author>", "<Second Author>", "..."]
year: <YYYY>
venue: "<conference/journal, or arXiv preprint>"
link: "<canonical URL: arXiv abs page, DOI, or publisher page>"
added: <YYYY-MM-DD>
category: "<area>/<topic>"
tags: ["<tag>", "<tag>"]
---

# <Short paper name> — <one-line takeaway in plain words>

**Main reference:** [<Full title> — <Authors> (<year>), <venue>](<canonical link>) — <reading guide: which sections to read closely and what is in them, which to skim, which figures/tables to read slowly and with which definitions; roughly how many pages. Code link if public.>

**Further reading:**
- [<Title> — <Authors> (<year>), <venue>](<link>) — <one line: how it relates (predecessor, baseline, competitor, counterpoint, tooling)>
- <2–4 entries in total>

**At a glance**

| | |
|---|---|
| **Datasets** | <every dataset / benchmark / environment used, with size or number of tasks; mark synthetic ones. "None (theory paper)" if there are no experiments> |
| **Metrics** | <every reported metric with direction, e.g. accuracy ↑, ECE ↓, optimality gap ↓> |
| **Paper's method** | **➤ <name>** — <method family, as specific as possible: for GNNs MPNN (GCN, GIN, ...), attention GNN (GAT, graph transformer), spectral GNN, ...; otherwise e.g. post-hoc calibration map, split conformal, MCTS + learned model> |
| **Compared with** | <each baseline with its family in parentheses, e.g. GAT (attention GNN), temperature scaling (post-hoc)> |
| **Main result** | **➤** <one sentence: the paper method's headline number against the strongest baseline, on which dataset and metric; for theory papers the main theorem in plain words> |

**Key results** (<Table/Figure number in the paper; mean ± std over how many seeds, if stated>)

| Method | Family | <Dataset 1: metric ↑/↓> | <Dataset 2: metric ↑/↓> |
|---|---|---|---|
| **➤ <paper's method>** | <family> | <value> | <value> |
| <strongest baseline> | <family> | <value> | <value> |

<Rules for the table: at most 6 rows and 4 result columns, only the comparisons that carry the paper's claim. ➤ marks the paper's own method (one row per variant); the best value in each column is bold, even if it belongs to a baseline. Copy numbers from the paper, never estimate them from a plot without writing "≈"; write "n/r" if not reported. No experiments: replace the table by the line "No experiments.">

**Why this matters** — <Introduction: 3–5 sentences. What design question or gap the paper addresses, why it is the reference for it, and what a reader should take away.>

**Core ideas**

<The bulk of the entry, focused on methodology. Use short italic run-in headings (*The problem.*, *The model.*, *Training.*, ...). Write out the key equations and algorithms in code blocks, define every symbol, and explain why each design choice is made. Embed the main results with concrete numbers and baselines inside this section, and flag caveats (unfair comparisons, missing details, inconsistencies) where they arise.>

**A small example**

<A worked toy example that makes the method concrete, with numbers that have been computed, not guessed. Omit this section only if no meaningful toy example exists.>

**How it connects**

- <Links to other summaries in this repo (relative paths) and why they relate.>
- <Connection to my research: MuZero / model-based RL, power grid topology control (Grid2Op/L2RPN, PPtopogym), calibration, RL theory — or "None obvious".>

**Check yourself**

1. <Question testing understanding of the method, not recall of numbers.>
2. <...>
3. <...>

<details><summary>Answers</summary>

1. <...>
2. <...>
3. <...>

</details>

<!-- INDEX ENTRY: goes into README.md, not into the review file. Used for new papers only; older index lines stay as they are.
- [<Title>](<path>) — <First author> et al., <year> · added <YYYY-MM-DD>
  - **Data:** <datasets> · **Metrics:** <metrics with ↑/↓>
  - **Methods:** **➤ <paper's method> (<family>)** vs. <main baselines with family>
  - **Result:** ➤ <headline number against the strongest baseline; or main theorem in a few words>
-->
