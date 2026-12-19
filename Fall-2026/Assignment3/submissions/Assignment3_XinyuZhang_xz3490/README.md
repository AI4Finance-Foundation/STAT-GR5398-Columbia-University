# Assignment 3: Individual Academic Paper Draft

Author: Xinyu Zhang  
UNI: xz3490  
Course: STAT GR5398, Fall 2026  
Track: Valuation / FinRobot  
Title: Auditing Point-in-Time Valuation Screens in a Modular Growth-Equity Portfolio

## Research scope

This individual paper examines data validity and the incremental portfolio effect of a valuation screen. Historical EV/EBITDA and peer P/E were implemented by Xinyu Zhang. The DCF method, portfolio filter, and portfolio experiments were implemented by Jiayi (Alisa) He (jh5111) in the Assignment 2 collaboration, and the two of us integrated the final module.

The additional analysis uses saved outputs only. It adds HAC uncertainty for the course example, normalized range widths, a matched-sample range comparison, and a descriptive hindsight annual envelope. It does not tune the strategy, construct new test labels, or run another backtest.

## Prior work and evidence

- [Assignment 2 submission](https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/tree/master/Fall-2026/Assignment2/submissions/Assignment2_jh5111_xz3490)
- Frozen experiment commit: 32a02b5a004dfc50a968538c0a28b426cfa48337, as recorded in the original run log. This is experimental provenance, not the commit of this individual paper or its later packaging.
- Supplied source archive: A2_final_for_Xinyu_1125.zip.
- Assignment 1 is background motivation; this paper makes no numerical claims from its report.

The evidence directory preserves selected Assignment 2 output tables and the original test log. The provenance manifest records their SHA-256 hashes and the original module hash. The course data bundle is excluded.

## Files

| File or directory | Purpose |
| --- | --- |
| paper.pdf | Compiled paper, 9 pages of main content and 1 reference page |
| paper.tex | Paper source using the course IEEE conference template structure |
| references.bib | Seven verified bibliographic entries |
| figures/ | Vector figures and high-resolution PNG versions |
| tables/ | Tables generated from the saved evidence |
| analyze_outputs.py | Rebuilds tables, figures, and analysis_summary.json |
| requirements-analysis.txt | Package versions for the additional CSV analysis |
| evidence/ | Archived outputs, checker result, original log, and provenance hashes |
| reference_checks.md | Primary-source links used to verify citations |
| IEEEtran.cls, IEEEtran.bst | Conference class and bibliography style, with their original notices |

## Reproduce the paper analysis

From this directory, install the analysis requirements and run:

    python -m pip install -r requirements-analysis.txt
    python analyze_outputs.py

The script verifies the evidence hashes before reading it. It uses CSV files, without the course data bundle or an API key. The original strategy-run instructions remain in Assignment 2 and are not rerun for this paper.

Compile with:

    latexmk -pdf paper.tex

The supplied PDF was compiled with latexmk and pdfLaTeX (TeX Live 2023). Packages, fonts, and the bibliography style must be available to the chosen LaTeX installation.

## Interpretation limits

The final log has three distinct test evaluations, each once at the same frozen commit. Earlier evaluator labels crossed split boundaries, and validation was consulted repeatedly; the paper therefore does not describe the entire workflow as a pristine untouched holdout. Some timestamps, corporate-action bases, and sector labels remain imperfect. The ideal envelope is explicitly noncausal, and missing advanced-baseline test runs are not fabricated.

## AI-tool disclosure

ChatGPT/Codex and Claude assisted with LaTeX typesetting, language polishing, reference verification, and running the analysis script. The empirical evidence comes from the shared Assignment 2 archive. I reviewed and revised the draft and take responsibility for its content.
