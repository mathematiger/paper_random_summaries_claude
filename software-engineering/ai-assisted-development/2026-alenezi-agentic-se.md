---
title: "Rethinking Software Engineering for Agentic AI Systems"
authors: ["Mamdouh Alenezi"]
year: 2026
venue: "arXiv preprint"
link: "https://arxiv.org/abs/2604.10599"
added: 2026-12-06
category: "software-engineering/ai-assisted-development"
tags: ["agentic-coding", "verification", "multivocal-literature-review", "software-engineering-education", "human-ai-collaboration", "position-paper"]
---

# Rethinking SE for Agentic AI — When code is cheap, the scarce resource is verification and specification; the paper argues this well but rests on a thin and partly unreliable evidence base

**Main reference:** [Rethinking Software Engineering for Agentic AI Systems — M. Alenezi (2026), arXiv:2604.10599](https://arxiv.org/abs/2604.10599) — a single-author position paper framed as a "structured multivocal literature review" (author at SDAIA, Riyadh). Read Table 1 first (the five-row "traditional vs. agentic era" contrast is the whole thesis in one place). Then read Section 4 closely (the four core competencies) and Section 5.3 (verification-first, human-in-the-loop lifecycle — the only process-level proposal). Read Section 3.3 slowly, because it holds the only real empirical anchor (Borg et al., two-phase experiment). Read Table 2 with suspicion: it is the paper's evidence table, and at least two of its rows are misattributed (see Core ideas). Skim Sections 5.1, 5.2 and 5.4 (curriculum, tooling and role recommendations; mostly lists). Section 6.4 (threats to validity) is worth reading against the conclusion. Figure 1 ("The Inversion of the Engineering Value") is only an image; the text never describes it. No code or data — there is nothing to release.

**Further reading:**
- [When Code Becomes Abundant: Redefining Software Engineering Around Orchestration and Verification — K. Kohl & L. Carro (2026), ICSE-FoSE](https://arxiv.org/abs/2602.04830) — a four-page vision paper published two months earlier with essentially the same thesis and vocabulary (abundance, orchestration, verification, accountability); not cited by Alenezi. Read it as the more compact statement of the idea.
- [Echoes of AI: Investigating the Downstream Effects of AI Assistants on Software Maintainability — M. Borg et al. (2025/2026), Empirical Software Engineering](https://arxiv.org/abs/2507.00788) — the preregistered two-phase experiment (151 participants) that is the strongest primary source the paper leans on; read its design to see what "maintainability" was actually measured as.
- [Measuring the Impact of Early-2025 AI on Experienced Open-Source Developer Productivity — J. Becker, N. Rush, E. Barnes & D. Rein (2025), METR](https://arxiv.org/abs/2507.09089) — counterpoint: an RCT with 16 experienced developers on their own large repositories, where AI tools made them *slower* despite their own forecasts of a speedup. Directly relevant to the paper's "decision velocity" story and not discussed by it.
- [HAI-Eval: Measuring Human-AI Synergy in Collaborative Coding — H. Luo et al. (2025), arXiv](https://arxiv.org/abs/2512.04111) — the actual source of the paper's 0.67% / 18.89% / 31.11% human–AI collaboration numbers (cited in the paper under different authors and venue).

**Why this matters** — The design question is how software engineering as a discipline — its curricula, tools, processes and roles — should be reorganised once LLM agents produce most of the code. The paper's answer is that the bottleneck moves from writing code to specifying intent and verifying the output, so the profession should be rebuilt around four competencies: intent articulation, systematic verification, multi-agent orchestration, and human accountability. It is not *the* reference for this view (Kohl & Carro say the same more crisply), but it is a convenient one-stop collection of the argument, its proposed changes and its open questions. The transferable lesson is a systems one: when generation capacity grows much faster than verification capacity, unverified output accumulates, and the investment should go into verification and specification first. The paper is also a useful cautionary example of what LLM-era literature reviews can look like when the citations are not checked.

**Core ideas**

*The thesis in one table.* Table 1 contrasts the two eras along five axes:

```
axis                 traditional                 agentic era
primary artifact     scarce, laborious code      abundant, disposable code
core role            manual authorship           strategic orchestration
bottleneck           writing syntax              verifying semantics
success metric       LOC / PR throughput         decision velocity + system reliability
teaching focus       language memorisation       architectural trade-offs
```

Everything else in the paper elaborates one of these rows. Note that "decision velocity" and "orchestration" are never operationalised, so the proposed success metric cannot be measured as written; the author concedes the construct-validity problem in Section 6.4.

*Method: a "structured multivocal literature review" that is not reproducible.* Section 2 says sources were found by iterative search and screening, selected for relevance, conceptual clarity and contribution, and analysed by qualitative thematic synthesis along four dimensions (role, verification, productivity/quality, transformations). It gives no databases, search strings, inclusion/exclusion criteria, time window or screening counts. The abstract speaks of 23 studies; Table 2 lists 12; the reference list has 32 entries, and the mapping between the three is never stated. "Structured" therefore means "organised by theme", not "systematic" in the Kitchenham sense. The four research questions are:

```
RQ1  How does the engineer's role change?
RQ2  What verification challenges arise from AI-generated code?
RQ3  What is the evidence on productivity, quality, maintainability?
RQ4  What transformations in education, tooling, process, practice follow?
```

*The empirical anchor (RQ3).* The one result that genuinely shapes the argument is Borg et al.: in Phase 1, developers with an AI assistant finished a feature task with a 30.7% median reduction in completion time; in Phase 2, *other* developers evolved that code without AI, and there was no significant difference in completion time or code quality versus a control group. The paper's reading — local speedups do not translate into downstream maintainability gains, so maintainability depends on process, not generation capability — is fair. The opposite reading (no *harm* to maintainability either) is equally supported and is what Borg et al. emphasise. Other numbers cited: watsonx Code Assistant deployment (gains, unevenly distributed); Chen et al. (performance drops on class-level and interdependent code); the HAI-Eval collaboration result (humans alone 18.89%, LLMs alone 0.67%, together 31.11% on tasks *designed* to need both — so this shows the benchmark works as intended, not that collaboration is generally three times better).

*Citation reliability — the main caveat.* I checked several entries of Table 2 against the actual papers:
- The HAI-Eval numbers come from Luo et al. (arXiv, November 2025), but the paper attributes them to "Smith, Garcia & Nguyen, ACM SIGSOFT FSE 2024" — wrong authors, wrong venue, and a year before the benchmark existed.
- MOSAICO is a real EU project, described in a 2025 CEUR workshop paper by Tisi, Cabot, Di Ruscio and Garcia-Dominguez; the paper cites it as "Rossi, Chen & Müller, ISSTA 2024".
- The same title ("dual-perspective review" of LLMs and code verification) appears under three different author sets ([8], [10], [30]); one reference ([29]) is a manufacturing paper cited for software tooling protocols (MCP, Agent-to-Agent).
- Correctly cited sources I verified: Borg et al., Fan et al. (ICSE-FoSE 2023 survey), Russinovich & Hanselman (CACM 2026).

My inference, not stated in the paper: the pattern (generic author triples, plausible venues, real findings attached to wrong metadata) looks like LLM-assisted reference generation that was not checked. Practically, every number in Table 2 other than those from the verified sources should be traced to a primary source before reuse — including the "53× cost difference at equal success rate, 917 vs. 3 tool calls" orchestration claim, which I could not locate.

*The four competencies (Section 4).*

```
C1  Intent articulation & architectural control
    requirements formalisation, constraint specification, turning stakeholder
    needs into machine-actionable directives
C2  Systematic verification & QA
    layered pipelines: static analysis + dynamic tests + formal methods +
    AI-assisted proof; semantic (not just syntactic) validation
C3  Multi-agent orchestration
    workflow design, resolving inter-agent conflicts, resource allocation,
    choosing team composition per task
C4  Human judgment & accountability
    business logic, UX, ethics, risk, regulation; humans sign off on
    architecture, security, deployment
```

The reasoning behind C2 is the most substantive part of the paper: AI code fails in ways that *look* plausible (semantic and security errors rather than syntax errors), and if LLMs act as both generator and verifier, their failures are correlated, so stacking more LLM checks gives less assurance than a naive independence argument suggests (RQ2). The cure proposed is hybrid probabilistic–deterministic verification. The toy example below makes this quantitative.

*Process proposal: a verification-first lifecycle (Section 5.3).* Not a formal model with stages but a set of practices: humans write the specification up front and agents implement it (spec-driven development); several agents cross-check each other to reduce single-model bias; assurance is layered (tests, formal proofs, runtime monitors), motivated by evidence that iterative AI refinement can *degrade* security (Fakih et al., 2025); and there are explicit human gates at architecture sign-off, security validation and production deployment, to avoid "accountability collapse". Metrics move from lines of code to verified-feature velocity and reliability.

*Education, tooling, roles (Sections 5.1, 5.2, 5.4).* Introductory courses around architecture, domain modelling and trade-offs; deliberately AI-free exercises to build foundations; assessment by process transparency and oral defence instead of plagiarism checks (Table 3); a preceptor model pairing seniors with juniors. The motivation is the "AI drag" from Russinovich & Hanselman: AI boosts seniors but slows early-career developers who cannot yet verify what it produces, which threatens the pipeline that produces future seniors. Tooling should move from autocomplete to orchestration platforms with provenance tracking and human-in-the-loop controls; new roles such as "AI Workflow Engineer" and "AI Quality Guardian" are proposed. None of this is evaluated, costed or tied to a case study.

*Limitations vs. conclusion.* Section 6.4 lists the right threats (undefined constructs, unspecified time window, sources of varying rigour, an unvalidated conceptual framework). The conclusion nonetheless claims that cross-study consistency strongly supports the central thesis — stronger than the evidence base, and much stronger once the citation problems are taken into account. The paper also does not engage with the METR result, which cuts directly against the assumed productivity gains for experienced developers in mature codebases.

**A small example**

Why "verification-first" and why LLM-on-LLM checking has limits (RQ2, C2). Take 1000 agent-generated changes, 20% of which contain a defect (200 defects). An LLM verifier misses an ordinary defect with probability 0.3. A fraction `s` of defects lies in a *shared* blind spot that every LLM verifier misses. A human reviewer misses 40% of what reaches them but has no shared blind spot with the models. Escaped defects (computed with a short script):

```
s     one LLM verifier   two LLM verifiers   reduction   two LLMs + human
0.00        60.0               18.0             70.0%          7.2
0.25        95.0               63.5             33.2%         25.4
0.50       130.0              109.0             16.2%         43.6
```

With independent errors (`s = 0`), a second LLM check removes 70% of escapes; with a common blind spot covering half the defects it removes only 16%, because the blind-spot defects (100 here) pass both checks no matter what. Adding a *differently failing* check (the human, or a deterministic one such as a type checker or a formal proof) is what attacks the correlated part: at `s = 0.5` it cuts escapes from 109 to 43.6. This is the quantitative content behind the paper's call for hybrid probabilistic–deterministic verification and diverse cross-verification.

The capacity side: if agents produce 40 changes per day and the team can properly verify 25, the unverified backlog grows by 15 per day — 75 after a week of 5 working days, 300 after 20. That is the "unverified technical debt" the paper warns about; the only fixes are slower generation, cheaper verification per change, or more verification capacity.

**How it connects**

- **[VRPAgent](../../combinatorial-optimization/llm-heuristic-discovery/2025-berto-vrpagent.md)** is a working instance of the paper's verification-first idea in miniature: the LLM writes only two narrow functions, and a fixed framework guarantees feasibility, so a bad generation costs time but never correctness. That is "constrain the generator, keep the verifier deterministic" done concretely rather than argued.
- **Calibration:** the correlated-failure argument for LLM verifiers is a calibration question — a verifier's confidence is only useful if its errors are not shared with the generator. The [grouping-loss entry](../../machine-learning/calibration/2023-perez-lebel-grouping-loss.md) is the relevant lens: a verifier can look calibrated on average while being systematically overconfident on exactly the subgroup of inputs where the generator fails.
- **MuZero / power-grid code (PPtopogym, Grid2Op):** no research connection to the RL methods themselves. As engineering practice for an agent-assisted research codebase, the useful bit is the layered, deterministic part of C2: strict typing (mypy), linting (ruff) and tests on the components where silent errors are expensive (MCTS value backup, reward and observation transforms, environment wrappers), so that correctness does not rest on a model's own review of its output.
- **Teaching (Python exercises for students, adult-education lecturing):** Section 5.1 and Table 3 are directly usable — AI-free foundation exercises, assessing the process (explain-your-solution, oral defence) rather than the artefact, and the "AI drag" argument for why beginners need to build verification skill before they lean on generation.

**Check yourself**

1. The paper calls itself a "structured multivocal literature review". What would it need to report for a reader to reproduce its source selection, and why does the gap matter more than usual here?
2. Borg et al. found a 30.7% speedup in Phase 1 and no difference in Phase 2. Explain why both "AI does not improve maintainability" and "AI does not harm maintainability" are consistent with this, and which design feature of Phase 2 makes the result about maintainability rather than about the original speedup.
3. In the toy example, why does adding a second LLM verifier help much less when `s` is large, and what property must an additional check have to reduce escapes substantially?

<details><summary>Answers</summary>

1. The databases searched, the exact search strings, the time window, inclusion and exclusion criteria, and the number of records found, screened and kept (the counts behind "23 studies"), ideally with a list mapping included studies to themes. It matters more than usual because the reference list contains misattributed and possibly non-existent entries; without a documented selection process, a reader cannot tell which claims rest on studies that actually exist and say what is claimed, and cannot rerun the search to check.
2. Phase 2 found no significant difference in either direction, so the data rule out a large effect either way but support neither a gain nor a loss; which sentence you write is a framing choice. The key design feature is that Phase 2 used *different* developers working *without* AI to evolve the code written in Phase 1: it measures how easy the code is for someone else to change, which is a property of the artefact, separating it from the authoring speedup measured in Phase 1.
3. Defects in the shared blind spot are missed by every LLM verifier, so they escape regardless of how many LLM checks are stacked; only the independent part (`(1 − s)·m`) shrinks, multiplicatively. When `s` is large, most escapes come from the shared part, so a second LLM check removes little. A check helps substantially only if its errors are (close to) independent of the existing checks on that shared part — a human reviewer, a different model family, or a deterministic method such as a type checker, test suite or formal proof.

</details>
