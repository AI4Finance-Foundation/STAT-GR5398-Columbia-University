# GR5398 26 Fall — Assignment 3: Academic Paper Draft

In Assignments 1 and 2, you ran end-to-end financial AI pipelines, built and audited your own module,
and evaluated its marginal contribution under strict point-in-time rules. In **Assignment 3**, you
turn your semester's work into a **publication-ready academic paper draft**.

**Due: Monday, Dec 14, 2026.**

**Individual assignment (no teams).** Every student writes and submits **one** independent paper
draft. If you worked in a team for Assignment 2, you may build on your shared experimental results,
but your paper draft — its framing, mathematical formulation, prose, and analysis — must be written
entirely by you.

---

## 1. Reference Paper

Study the structure, technical rigor, and writing style of our reference paper:

> **FinRL-X: An AI-Native Modular Infrastructure for Quantitative Trading**  
> Hongyang Yang, Boyu Zhang, Yang She, Xinyu Liao, Xiaoli Zhang (AI4Finance Foundation)  
> *DMO-FinTech Workshop at PAKDD 2026* · [arXiv:2603.21330](https://arxiv.org/abs/2603.21330)

The co-authors of this paper are **former students of STAT GR5398** who turned their course research
into a peer-reviewed workshop publication. Notice how the paper:

- Frames a concrete, practical gap (the backtesting-to-live-execution divide in quantitative trading),
- Formalizes a clean system model and modular contract (target weight vector $w_t$ separating strategy from execution),
- Evaluates against clear baselines across multiple metrics (both utility and operational/cost dimensions), and
- Reports findings honestly, including limitations and deployment constraints.

Your goal is to produce a draft of comparable clarity and rigor based on your own research this
semester (Valuation / FinRobot, Timing / FinRL-Trading, FinGPT financial sentiment, Selection model
retraining, or modular portfolio infrastructure).

---

## 2. Mandatory Paper Structure

Your paper **must** follow the exact section, paragraph, and sentence structure below (a ready-to-use
LaTeX starter template is provided in [`paper_template.tex`](./paper_template.tex)). Pay close
attention to the **fixed phrases** marked in quotes.

### 0. Title
A concise, specific academic title that states the problem and your proposed scheme or finding.

---

### 1. Abstract (Exact 7 Sentences)
Write **7 sentences in total**, following this exact progression:

1. **Background → target scenario**: Establish why the target scenario/issue is important.
2. **Challenges**: State two or three specific challenges that make this issue difficult (the exact challenges your solution will address).
3. **Proposal (fixed opening)**: One summary sentence beginning with:  
   `"In this paper, we propose a novel scheme that does ..."`
4. **Basic idea *(optional)***: State how, using a new tool or exploiting a new property, you are able to achieve this goal.
5. **First contribution (fixed word)**: `"First, ..."`
6. **Secondly contribution (fixed word)**: `"Secondly, ..."`
7. **Thirdly contribution (fixed word)**: `"Thirdly, ..."`

---

### 2. Introduction (5 Paragraphs)
Structure the Introduction into **five focused paragraphs**:

- **P1 — Background to target scenario/issue (central sentence)**
  1. Establish that we are targeting an important scenario and show *why* it matters.
  2. Show that the target issue has promising practical applications, giving **two or three concrete examples**.
  3. Identify **two or three challenges** that make the target issue difficult.
- **P2 — Limitations of existing works**
  1. Show how one line of existing approaches fails in one way.
  2. Show how another line of existing approaches fails in another way.
  3. **Conclusion sentence**: State why it is important to have a solution that achieves one or two key advantages (your goals / solutions to the challenges) for practical applications.
- **P3 — Basic Idea**
  - Explain how, *with a new tool or by exploiting a new property*, we are able to solve the problem.
  - Justify why this idea is feasible and technically sound.
- **P4 — Summary of Work**
  1. One summary sentence starting with the **fixed words**:  
     `"In this paper, we propose a novel ... scheme that ..."`
  2. Add one sentence pointing out the key advantages of the proposed scheme.
  3. Summarize your three main contributions using the **fixed words**:  
     `"First, ..."` / `"Secondly, ..."` / `"Thirdly, ..."` (sentences 3–5).
- **P5 — Paper Organization**
  - Briefly outline the remainder of the paper section by section.

---

### 3. Related Works
*(Note: If formatting for a NeurIPS-style venue, Related Works may be merged into the Introduction;
otherwise keep it as a standalone Section 3.)*

- **P1 — Taxonomy**: State that existing works can be classified into **two or three categories/approaches**.
- **P2 — Approach One (limitations)**:
  - One summary sentence of its basic idea.
  - Give **two or three representative examples** (with real citations).
  - Point out specifically how it is not enough for your target problem.
- **P3 — Approach Two (limitations)** *(and P4 if three categories)*:
  - One summary sentence of its basic idea.
  - Give **two or three representative examples** (with real citations).
  - Point out specifically how it is not enough for your target problem.

---

### 4. System Model and Problem Formulation / Statement
Organize into clear subsections:

- **S1. Notations**
  - Define all mathematical symbols consistently: vectors, matrices, tensors; universe/system size (e.g., number of assets $N$, lookback horizon $L$, rebalancing dates $T$); norms, probability/expectation operators, transpose, etc. A compact notation table is strongly encouraged.
- **S2. Model 1 (System / Pipeline Model)**
  - Formalize the objects, entities, interfaces, mechanisms, policies, and protocols of your system (e.g., point-in-time `DataView` filtration $\mathcal{F}_t$, valuation/timing module interface, portfolio weight vector $w_t$, weekly rebalancing and transaction-cost execution protocol).
- **S3. Model 2 (Stochastic / Learning / Signal Model)**
  - Formalize the underlying random processes, structural assumptions (e.g., low-rank, sparse, factor structure, regime dynamics), training/fine-tuning or estimation processes, dimensionality reduction, and formal definitions of performance metrics.
- **S4. Problem Statement / Formulation**
  - Formulate the core task formally (e.g., as an optimization, control, estimation, or under-determined inverse problem):
    - **Objective function**: loss function, risk-adjusted utility, or target structure.
    - **Constraints**: point-in-time causality ($\mathcal{F}_t$-measurability), long-only / weight bounds, exposure limits, turnover/transaction-cost constraints, etc.

---

### 5. Solutions
- **S1. Overview**
  - Present the overall design/framework of your solution (include an architecture diagram).
  - Justify why the design is sound and reasonable.
  - Provide a high-level structure of the key components or steps.
- **S2. Key Component / Step One**
  - Detailed technical design, equations, and algorithm/pseudocode for the first core component.
- **S3. Key Component / Step Two** *(add S4 if needed)*
  - Detailed technical design, equations, and algorithm/pseudocode for the second core component.

---

### 6. Performance Analysis
Analyze the theoretical, statistical, or algorithmic properties of your scheme across at least two
analytical dimensions:

- **S1. Metric 1**
- **S2. Metric 2**

Focus on properties relevant to your scheme, such as:
- Accuracy, estimation error bounds, or statistical power / finite-sample IC variance,
- Convergence to optimality or stability/whipsaw bounds,
- Convergence rate,
- Sample complexity, computational complexity (time), storage/memory complexity, or communication/API overhead.

---

### 7. Performance Evaluations
- **S1. Experiment Setup**
  - Describe the computing platform, software stack, datasets, point-in-time protocol, and `dev` / `val` / `test` split.
  - **P1 — Compared Algorithms**: Compare against a complete spectrum of baselines:
    1. The **general** baseline (e.g., course selection-only run A, or standard market benchmark SPY/QQQ),
    2. The **naive** baseline (e.g., trailing-P/E example, `full` exposure, or `sma200`),
    3. The **optimal / ideal** reference (e.g., oracle/upper-bound or hindsight/frictionless reference where applicable),
    4. The **state-of-the-art** baseline (e.g., course 6-factor risk `engine`, FinRobot default pipeline, or published SOTA),
    5. **Your proposed scheme**.
  - **P2 — Performance Metrics**: Evaluate **two kinds of metrics**:
    1. **Utility metrics** (e.g., Sharpe ratio, CAGR, max drawdown, Calmar ratio, Rank IC, range coverage),
    2. **Cost metrics** (e.g., turnover, transaction cost drag, runtime per rebalance, compute/VRAM/API cost, coverage loss).
- **S2. Result One**
  - Primary evaluation results (tables + publication-quality figures) with quantitative interpretation.
- **S3. Result Two**
  - Ablation study, robustness across regimes/years/crises, sensitivity analysis, or negative-result diagnosis.

---

### 8. Conclusions
- Start with a clear summary sentence (`"In this paper, we have ..."`),
- Summarize your concrete contributions and honest practical takeaways (including what did *not* work and promising directions for future work).

---

## 3. Formatting & Length Guidelines

- **Format**: LaTeX two-column conference paper (e.g., IEEEtran, ACM, or NeurIPS format). You may start directly from [`paper_template.tex`](./paper_template.tex).
- **Length**: **6–10 pages** of main content (excluding references and optional appendices).
- **Figures & Tables**: Vector graphics (PDF/EPS) or high-DPI PNGs with readable axis labels, self-contained captions, and `booktabs`-style tables. Every number in your paper must match your actual reproducible experiment outputs.
- **References**: Use BibTeX (`.bib`). **Every citation must be real and verified** — hallucinated or fabricated references will result in a severe grading penalty.

---

## 4. What to Submit

One individual submission per student. Create a folder under `submissions/` named:
`submissions/Assignment3_Name_UNI/` (e.g. `submissions/Assignment3_JaneDoe_jd1234/`). Include:

1. `paper.pdf` — your compiled academic paper draft.
2. `paper.tex` and `references.bib` (plus any `figures/` directory) so the paper can be compiled from source.
3. `README.md` — your name, UNI, paper title, track/topic, pointers to the Assignment 1/2 outputs used, and a brief AI-tool disclosure statement.
4. *(Optional)* Any new plotting/analysis scripts if you generated additional experiments or figures beyond Assignment 2.

Open a pull request against `master`. Do **not** create a new branch in the main repo, and do **not** commit the course data bundle.

> [!WARNING]
> ⚠️ **DO NOT SUBMIT YOUR OWN API KEY ONTO GITHUB!!!**

---

## 5. Grading (100)

| Item | Points |
| --- | --- |
| Adherence to required paper structure & fixed phrases (Sections 0–8, 7-sentence Abstract, 5-paragraph Intro) | 20 |
| System Model & Problem Formulation rigor (Section 4 notations, models, objective, constraints) | 15 |
| Proposed Solution design, soundness, and clarity (Section 5) | 15 |
| Performance Analysis: theoretical / statistical / complexity analysis (Section 6) | 15 |
| Performance Evaluations: full baseline spectrum, utility + cost metrics, verified numbers (Section 7) | 20 |
| Academic writing quality, real citations, figures/tables, and LaTeX presentation | 15 |

**Academic integrity & AI tools:** You may use AI tools for LaTeX formatting and language polishing,
but the research framing, experimental numbers, analysis, and writing must be your own individual
work. Unedited agent output, placeholder text, unverified numbers, or hallucinated citations will
lose substantial credit.
