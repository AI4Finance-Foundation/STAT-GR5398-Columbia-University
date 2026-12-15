# STAT GR5398 — Assignment 3

- **Name:** Kevin Ma
- **UNI:** km4189
- **Paper:** Risk-Constrained Hybrid Market Timing for Machine Learning–Selected Equity Portfolios: A Point-in-Time Empirical Study
- **Track:** Timing / FinRL-Trading
- **Submission:** Individual

## Prior assignments and research inputs

- **Assignment 1:** *From Machine Learning Stock Selection to Portfolio Construction: A Comparative Backtesting Study* (October 2026; report archived as `5398_Assignment_1.pdf`). The portfolio construction comparisons and point-in-time membership audit motivate the present study. Its backtest returns are not pooled with the Assignment 2 results.
- **Assignment 2:** `Assignment2_KevinMa_km4189/` (see its `README.md`, `Report.pdf`, `student_timing.py`, `train_timing.py`, and `output/`). The paper uses the final 28% volatility-target configuration with the conditional 80% bull-market floor. Frozen pre-TEST commit: `93c3d68096f27c8918a04aa7c8f64315f7226a39`. The main evidence is archived in `output/ablation_{dev,val,test}.csv`, `output/timing_eval_{dev,val,test}.csv`, `output/timing_crises_{dev,val}.csv`, the sensitivity and internal comparison CSVs, and the corresponding equity, trade and statistics files. The original two TEST invocations are recorded in `output/test_runs.jsonl`.

## Files and reproduction

- `paper.pdf`: compiled paper draft.
- `paper.tex`, `references.bib`, `paper.bbl`, `figures/`: LaTeX source and figure assets. Compile using the IEEEtran document class, pdfLaTeX and BibTeX (or upload the source files and figures to Overleaf).
- `build_evaluation.py`: regenerates the portfolio NAV/drawdown figure and the idealized DEV oracle from the original Assignment 2 archive.
- `oracle_dev.csv`: archived output of the idealized DEV oracle calculation.
- `compute_cost_metrics.py`: calculates cumulative modeled transaction costs and annualized relative costs from the original Assignment 2 trade and equity records.

With NumPy, pandas and Matplotlib installed, run from this submission directory:

```sh
python build_evaluation.py /path/to/Assignment2_KevinMa_km4189.zip
python compute_cost_metrics.py /path/to/Assignment2_KevinMa_km4189/output
```

These scripts use existing experiment archives; they do not retrain the model or invoke the official TEST evaluator. The oracle is a hindsight reference restricted to DEV, not an executable strategy. The original course data bundle is not included.

## AI-tool disclosure

ChatGPT and Gemini assisted with manuscript drafting and revision.
