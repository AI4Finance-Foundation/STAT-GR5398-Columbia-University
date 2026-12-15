# The Cost of Valuation Screening under Learned Equity Budgets

**Zeyu Gu** · **zg2556** · Columbia University · STAT GR5398 · Fall 2026 · Assignment 3

**Track** — FinRobot valuation, with FinRL portfolio allocation and a FinGPT-inspired news adjustment.

## Research question

What changes when a weekly equity portfolio adds a valuation screen to an existing allocation policy, and what price of drawdown protection justifies the resulting return difference?

The three digits in the paper indicate valuation, learned allocation and news, in that order. The core comparison holds the same weekly allocation instructions fixed and switches from 010 to 110. The comparison of 010 with 111 also changes news. The original ledger and a Discovery share-conversion replay cover the same dates.

## Assignment sources

- [Assignment 1 · FinRobot submission](https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/tree/master/Fall-2026/Assignment1/FinRobot/submissions/Assignment1_ZeyuGu_zg2556) provides the background on financial research workflows. No Assignment 1 performance number enters the paper.
- [Assignment 2 · archived submission](https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/tree/dc0f29e5360769aa944fa0f48cecc37512e40bbc/Fall-2026/Assignment2/submissions/Assignment2_ZeyuGu_zg2556) provides the original valuation rule, archived weekly marks, selection and valuation runs A and B, and the prior headline-scoring experiment. See the [valuation implementation](https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/blob/dc0f29e5360769aa944fa0f48cecc37512e40bbc/Fall-2026/Assignment2/submissions/Assignment2_ZeyuGu_zg2556/student_valuation.py) and [outputs](https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/tree/dc0f29e5360769aa944fa0f48cecc37512e40bbc/Fall-2026/Assignment2/submissions/Assignment2_ZeyuGu_zg2556/output). Only Dev and Val are used here.
- The joint replays, fixed-budget and single-seed comparisons, selection diagnostics, trade attribution and preference analysis extend Assignment 2. The PPO and A2C models used FinRL 0.3.7 with a custom weekly environment. The archived classifier used GPT-2 small with a low-rank update. It did not use an official FinGPT checkpoint.

Dev runs from January 3, 2017 to December 31, 2021. Val runs from January 3, 2022 to December 29, 2023. Validation was examined repeatedly, so the analysis is exploratory. This paper uses no course test-period observations or results.

## Build the paper

Open `paper.pdf` to read the paper. To edit it, use `paper.tex` as the main document. The `sections`, `figures` and `tables` folders, `style.tex` and `references.bib` must stay at their relative paths. The class and bibliography style are IEEEtran. No Python step is required to compile.

```sh
tectonic paper.tex
```

An alternative is to use pdfLaTeX with BibTeX, followed by two more pdfLaTeX passes. A TeX installation must provide IEEEtran, the standard T1 fonts, amsmath, amssymb, graphicx, booktabs, cite and hyperref.

## Check the main calculations

`analysis/validation_indices.csv` contains eight derived portfolio wealth indices, each rebased to 100 at the first close. The four original and four conversion series cover the two algorithms with valuation off and on, always with news disabled. No raw price series, course data bundle, model weights or credentials are included.

```sh
python3 analysis/audit.py
```

The script uses the Python standard library to check cumulative return differences, maximum depth saved, break-even preferences, and the original recovery dates against the paper. It also checks mean and tail depth thresholds on the original ledger. To regenerate all three figures, install ReportLab and use `python3 analysis/audit.py --figures`. The supplied indices support a check of the path calculations. Rebuilding the underlying training, stock diagnostics and trade attribution requires the course environment and original experimental outputs.

## AI-tool disclosure

I used OpenAI ChatGPT and Codex for LaTeX formatting, grammatical corrections, and polishing the academic language of the manuscript.