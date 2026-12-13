# Overvaluation Screens in Growth Portfolios

**Full title**  
Overvaluation Screens in Growth Portfolios: Evidence from Two Rankings and Executed Trades

**Author**  
Xinru Xiao, UNI xx2524. Individual project, STAT GR5398, Fall 2026. Track: Valuation / FinRobot, with selection retraining as a robustness comparison.

## Paper files

Open paper.tex as the main file. The manuscript uses the course IEEEtran conference layout. Figures are embedded vector PDFs. The bibliography is in references.bib. The typeset paper is paper.pdf. In Overleaf select XeLaTeX and recompile; locally run latexmk -xelatex paper.tex with BibTeX available, or tectonic paper.tex.

## Empirical sources

The reported experiments use the author's frozen Assignment 2 results. No separate Assignment 1 stock-specific valuation is used as portfolio evidence.

- [Assignment 2 submission and replication instructions, exact revision](https://github.com/xx2524/STAT-GR5398-Columbia-University/tree/3aa940a682de29e8774075c36f9d26ea466e20c9/Fall-2026/Assignment2/submissions/Assignment2_XinruXiao_xx2524)
- [Recorded A/B/C/D evaluations, portfolio paths and trade journals](https://github.com/xx2524/STAT-GR5398-Columbia-University/tree/3aa940a682de29e8774075c36f9d26ea466e20c9/Fall-2026/Assignment2/submissions/Assignment2_XinruXiao_xx2524/output)
- [Coverage, signal, cost, endpoint, threshold and annual summaries](https://github.com/xx2524/STAT-GR5398-Columbia-University/tree/3aa940a682de29e8774075c36f9d26ea466e20c9/Fall-2026/Assignment2/submissions/Assignment2_XinruXiao_xx2524/analysis)
- [119-month v2 feature ablation with both portfolios](https://github.com/xx2524/STAT-GR5398-Columbia-University/tree/3aa940a682de29e8774075c36f9d26ea466e20c9/Fall-2026/Assignment2/submissions/Assignment2_XinruXiao_xx2524/bonus/feature_ablation_v2)
- [Frozen course source](https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/tree/f5df2feab002b4d463fdd3bf30c34f6d91c0e49a/Fall-2026/Assignment2/source_code)
- [Earlier public summary](https://medium.com/@xx2524/does-valuation-improve-a-growth-stock-portfolio-b41963156218)

## Reproducing the paper extensions

Use a checkout of each linked revision. Install the official course data bundle separately in the source_code/data directory. From this Assignment 3 folder, with the three path variables pointing to the frozen Assignment 2 submission directory, the official source_code directory, and a new working directory for baseline output, run:

    python scripts/reproduce.py "$A2_SUBMISSION" "$COURSE_SOURCE" "$REPLAY_DIR" --run-baselines

The script launches the course SMA200 and engine policies and the selection-only control in a separate working directory with PYTHONHASHSEED=0. It creates a link there to the course selection configurations. Reuse the resulting directory without --run-baselines to regenerate figures and derived CSVs without rerunning portfolio evaluations. This replay used macOS arm64, Python 3.13.9, pandas 2.3.3, NumPy 2.3.5, PyArrow 21.0.0 and Matplotlib 3.10.6, with the installed course backtester dependencies. The frozen A2 README gives the separate retraining environment.

- results/portfolio.csv contains the two archived rankings, market benchmarks, hindsight choice, new course timing baselines and replication control. Only the new controls have max_abs_control_nav_diff_usd. Validation first differs in the December 4, 2023 orders; its new control ends at −6.24% compared with the archived −5.84%.
- results/contributions.csv reports gross, fee and net contributions in percentage points, B less A. The script reconstructs each book from its signed fills and checks against its own wealth series to within 0.001 percentage point. The ledger is portfolio accounting; it does not assign a causal effect to any single filing.
- results/intervals.csv contains 3,000 circular-block draws summarized as 95% percentile intervals for the annualized arithmetic mean paired daily return difference. The seed is 2524. No intervals are produced when fewer than two full blocks fit.
- results/baseline_test_runs.jsonl records three additional course test invocations. The original study had twelve across experiments. These extensions are retrospective and use no new test observations.
- The source for the development threshold counts is development_all_candidate_rule_sensitivity.csv in the frozen analysis directory. The strict endpoint comparisons come from price_endpoint_summary.csv. Aggregate signal and coverage statistics come from signal_diagnostics.csv and valuation_coverage.csv.

## AI assistance

OpenAI Codex assisted with drafting the manuscript, formulating equations, implementing the additional empirical analyses, generating figures, and preparing and checking the LaTeX project. The archived course experiments and the paper-specific replay and resampling outputs are identified above.
