# STAT GR5398 — Assignment 3

**Name:** Quanjing He  
**UNI:** qh2305  
**Title:** Recovery-Aware Market Timing for Quantitative Equity Portfolios: Empirical Evidence and Complementary Machine Learning Analysis  
**Track/topic:** Market timing (E5, primary); ensemble equity selection (S9, complementary independent study).

## Paper and compilation

`paper.pdf` is the compiled IEEE conference-format draft. `paper.tex` is the main document; `section_*.tex`, `tables/`, `figures/`, and `references.bib` are its supporting files. `paper.bbl` is included as a bibliography build artifact for environments without BibTeX.

In Overleaf, select `paper.tex` as the main document and pdfLaTeX as the compiler. For a local TeX Live installation with BibTeX, run `pdflatex paper`, `bibtex paper`, `pdflatex paper`, and `pdflatex paper`. With the supplied `.bbl`, two pdfLaTeX passes also compile the current unchanged bibliography.

## Experimental evidence

Paths below are relative to the respective Assignment 1 or 2 archive roots; the original data and outputs are not duplicated in this submission.

- Assignment 2 (`Assignment2_QuanjingHe_qh2305`): `student_timing.py`, `output/ablation_dev.csv`, `output/ablation_val.csv`, `output/ablation_test.csv`, `output/dev_E5_parameter_sensitivity_full.csv`, `output/dev_phase2_portfolio_crises.csv`, `output/final_E5_lock.json`, `output/test_runs.jsonl`.
- Assignment 1 (`Assignment1_QuanjingHe_qh2305`): `results/strategy/ensemble_models/final_evaluation.csv`.
- Assignment 1 full archive (`Assignment1_Quanjing He_qh2305`): `results/strategy/ensemble_models/final_costs.csv`, `results/strategy/ensemble_models/final_audit/final_audit_summary.csv`, `results/strategy/ensemble_models/final_audit/filing_sensitivity/sensitivity_impact.csv`.

E5 and S9 were evaluated independently. The paper uses archived results; the locked E5 test was not rerun for this paper. Independent clean-environment replication and an oracle comparison remain outstanding. No course data bundle or API credentials are included.
