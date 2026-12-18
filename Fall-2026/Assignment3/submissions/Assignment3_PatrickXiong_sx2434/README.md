# A Two-Vote Valuation Filter for Growth Stocks

**Patrick Xiong** (UNI `sx2434`)<br>
Department of Statistics, Columbia University<br>
STAT GR5398 · Fall 2026 · Assignment 3<br>
**Track** · Valuation / FinRobot

[Paper](paper.pdf) · [LaTeX source](paper.tex) · [Equations and algorithms](technical.tex) · [Bibliography](references.bib) · [Figures](figures/) · [Tables](tables/)

## Course results

A ranks growth stocks using the course scores. B excludes a stock when its prior close exceeds at least two upper valuation bounds. Both use the same cash target and costs. Validation Sharpe selected B. The holdout was evaluated once in Assignment 2. Table 10 keeps the original course fills in every split.

| Period | Net CAGR A → B | Maximum loss A → B | Loss reduction | Calmar A → B |
|---|---:|---:|---:|---:|
| Development | 26.71% → 21.25% | 32.99% → 34.46% | −1.47 pp | 0.810 → 0.616 |
| Validation | −3.20% → 1.77% | 42.52% → 34.10% | +8.42 pp | −0.075 → 0.052 |
| Holdout | 42.84% → 41.37% | 30.53% → 27.75% | +2.78 pp | 1.403 → 1.491 |

Loss is the magnitude of maximum drawdown. [Benchmark rows](tables/comparison.csv) use signed drawdowns. The [changes](tables/changes.csv), [drawdown windows](tables/windows.csv) and [Calmar calculations](tables/calmar_check.csv) use the same portfolios.

## Post hoc exploratory checks

We designed the share conversion and random exclusions after seeing development, validation and test results. They use development and validation only. The exchange applies to validation. Neither check replaces Table 10.

The table gives the share of random paths that matched or exceeded B, including ties. Each path holds random ticker priorities fixed and matches the weekly number of exclusions within each original rank band. Drawdown improvement is A's maximum loss minus the comparison portfolio's maximum loss.

| Sample | Net CAGR at least B | Drawdown improvement at least B |
|---|---:|---:|
| Development, course | 381/500 (76.2%) | 420/500 (84.0%) |
| Validation, course | 169/500 (33.8%) | 13/500 (2.6%) |
| Validation, WBD | 288/500 (57.6%) | 43/500 (8.6%) |

After April 8, 2022, A held 477 shares of DISCK and B held 509. Neither could sell them. Converting the holding to WBD at 1:1 before the next open reduced the cash-shortfall count from 90 to 0 weeks for both portfolios. The P5–P95 width of the paired B minus A CAGR gap under random buy order went from 2.94 to 0.00 percentage points. The validation drawdown advantage did not appear in development. B's lists were more stable than most random lists. These descriptive frequencies are not p-values.

The archived [A2 weighted placebo][oldplacebo] used gross target returns. This comparison uses the formal two-vote screen with simulated orders and costs. The percentages are not directly comparable. The [ANET week](tables/anet_week.csv) belongs to the weighted extension. Table 18's 90% intervals apply only to that strategy's first-close CAGR gap against A. We did not rerun it with WBD.

## Prior work and sources

**Assignment 1.** Patrick Xiong’s [FinRL-Trading strategy comparison][a1] provides background on portfolio evaluation. No Assignment 1 returns, predictions or holdings enter the reported experiments.

**Assignment 2.** The [joint archive][team] documents the division of work. Jiao Xu developed the historical EV/EBITDA module. Patrick Xiong developed DCF and peer P/E, integrated the voting rule, ran the portfolio experiments and audited execution. The [valuation implementation][methods] uses the [course code][course]. Algorithm 2 follows the [rebalance loop in the course backtester][orders].

| Paper material | Archived outputs |
|---|---|
| Rule choice and formal portfolio results | [Selection protocol][protocol], [development][dev], [validation][val], [holdout][test] and the [single official test record][ledger] |
| Drawdowns, annual returns and attribution | [Formal results][formal], including daily A/B NAVs for development and validation. The holdout comparison uses the archived summary only. |
| Valuation examples and signal comparisons | [Rebalance inputs, holdings and trades][cases] and [matched signals][signals] |
| Post hoc weighted strategy | [Weighting comparison][weights], [specification][weighted] and [ANET cash, orders and NAVs][anet] |
| Passive ETFs | Xinru Xiao’s [SPY and QQQ metrics][xiao] and the [benchmark rows archived with the team results][passive] |
| Six-factor timing engine | Xiaoyu Zhang’s [development][zdev], [validation][zval] and [holdout][ztest] ablations. Only the `C_timing_engine` rows supply the engine comparison. |
| Paired circular bootstrap | [Daily NAVs][formal], [calculation](scripts/paired_bootstrap.py) and [estimates](tables/paired_bootstrap.csv) |
| NVIDIA and ANET counterfactuals | [Development case curves][cases], [NVDA exemption logic][episode], [ANET counterfactuals][afills] and [weighted intervals][aci] |
| DISCK conversion | [Zeyu Gu's A2 conversion][gu], [protocol](scripts/overnight/protocol_disck.json) and [validation paths](scripts/overnight/paths_disck.csv) |
| Random exclusions | [Weekly quotas](scripts/overnight/placebo_counts.csv), [original summaries](scripts/overnight/summary.csv), [priority by execution](scripts/overnight/table_followup.csv) and [paper estimates](tables/exclusions.csv) |

[The Assignment 2 output guide][guide] documents how the course results were produced. The starting manuscript is the [merged course submission][merged]. The archived overnight scripts and outcome CSVs come from `research-overnight` at `03dd26b36bb1fd6929922600f8f8cf9becd7da9e`. See the [replay instructions](scripts/overnight/README.md) for the cloud environment, preparation, checks and portability changes. The course data bundle is excluded.

## Build the paper

Run this in the submission directory with pdfLaTeX, BibTeX and latexmk. All figure and TeX inputs are included. The build needs no network, market data or simulation.

```sh
latexmk -norc -pdf -interaction=nonstopmode -halt-on-error paper.tex
```

## Regenerate the revised tables and figure

The data and figure scripts used Python 3.12, NumPy 2.3.5, ReportLab 4.4.10 and pypdfium2 5.13.0. Set `COURSE` to a checkout of the [course revision][merged]. Run the commands in this submission directory. These commands use saved outputs only. They do not run a strategy.

```sh
A2="$COURSE/Fall-2026/Assignment2/submissions/Assignment2_sx2434_jx2687/output"
python3 -B scripts/paired_bootstrap.py "$A2/formal" --out tables/paired_bootstrap.csv
python3 -B scripts/generate_tables.py "$A2"
python3 -B scripts/plot_exclusions.py
latexmk -norc -pdf -interaction=nonstopmode -halt-on-error paper.tex
python3 -B scripts/audit_pdf.py paper.pdf
```

The paired bootstrap starts at the first close. Each split resets the NumPy generator to seed 20261124. It samples 5,000 sets of 20-session circular blocks, using the same dates for A and B. The last block is truncated to preserve the original return count. The 95% intervals use percentiles of unrounded differences. The point differences use the published course precision. Sharpe uses simple close-to-close returns, the sample standard deviation and a zero risk-free rate.

[The number check](tables/number_check.csv) traces the revisions to saved CSVs and the compiled pages. Paths beginning with `formal/` or `extension/` are relative to the A2 output directory. Bare filenames refer to [the overnight archive](scripts/overnight/). The [figure bins](tables/figure_bins.csv) include their lower edge and exclude their upper edge. Figure 7 places a bin edge at B so ties count with paths above B.

## AI tool disclosure

I used ChatGPT/Codex, Claude, and Gemini only for LaTeX formatting and language polishing. The research framing, experiments, analysis, numerical verification, and final text are all my own, with no unedited AI output.

[a1]: https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/blob/dc0f29e5360769aa944fa0f48cecc37512e40bbc/Fall-2026/Assignment1/FinRL-Trading/submissions/Assignment1_PatrickXiong_sx2434/results/three_strategy_comparison.csv
[team]: https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/blob/dc0f29e5360769aa944fa0f48cecc37512e40bbc/Fall-2026/Assignment2/submissions/Assignment2_sx2434_jx2687/README.md#individual-contributions
[methods]: https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/blob/dc0f29e5360769aa944fa0f48cecc37512e40bbc/Fall-2026/Assignment2/submissions/Assignment2_sx2434_jx2687/student_valuation.py
[course]: https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/tree/dc0f29e5360769aa944fa0f48cecc37512e40bbc/Fall-2026/Assignment2/source_code
[orders]: https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/blob/dc0f29e5360769aa944fa0f48cecc37512e40bbc/Fall-2026/Assignment2/source_code/portfolio/backtester.py#L148-L168
[protocol]: https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/blob/dc0f29e5360769aa944fa0f48cecc37512e40bbc/Fall-2026/Assignment2/submissions/Assignment2_sx2434_jx2687/protocol/selection.txt
[dev]: https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/blob/dc0f29e5360769aa944fa0f48cecc37512e40bbc/Fall-2026/Assignment2/submissions/Assignment2_sx2434_jx2687/output/ablation_dev.csv
[val]: https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/blob/dc0f29e5360769aa944fa0f48cecc37512e40bbc/Fall-2026/Assignment2/submissions/Assignment2_sx2434_jx2687/output/ablation_val.csv
[test]: https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/blob/dc0f29e5360769aa944fa0f48cecc37512e40bbc/Fall-2026/Assignment2/submissions/Assignment2_sx2434_jx2687/output/ablation_test.csv
[ledger]: https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/blob/dc0f29e5360769aa944fa0f48cecc37512e40bbc/Fall-2026/Assignment2/submissions/Assignment2_sx2434_jx2687/output/test_runs.jsonl
[formal]: https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/tree/dc0f29e5360769aa944fa0f48cecc37512e40bbc/Fall-2026/Assignment2/submissions/Assignment2_sx2434_jx2687/output/formal
[cases]: https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/tree/dc0f29e5360769aa944fa0f48cecc37512e40bbc/Fall-2026/Assignment2/submissions/Assignment2_sx2434_jx2687/output/formal/cases
[signals]: https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/blob/dc0f29e5360769aa944fa0f48cecc37512e40bbc/Fall-2026/Assignment2/submissions/Assignment2_sx2434_jx2687/output/evaluation/matched_signals.csv
[weights]: https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/blob/dc0f29e5360769aa944fa0f48cecc37512e40bbc/Fall-2026/Assignment2/submissions/Assignment2_sx2434_jx2687/output/extension/weights/summary.csv
[weighted]: https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/blob/dc0f29e5360769aa944fa0f48cecc37512e40bbc/Fall-2026/Assignment2/submissions/Assignment2_sx2434_jx2687/output/extension/protocol.json
[anet]: https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/tree/dc0f29e5360769aa944fa0f48cecc37512e40bbc/Fall-2026/Assignment2/submissions/Assignment2_sx2434_jx2687/output/extension/anet
[xiao]: https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/blob/dc0f29e5360769aa944fa0f48cecc37512e40bbc/Fall-2026/Assignment2/submissions/Assignment2_XinruXiao_xx2524/analysis/benchmark_metrics.csv
[passive]: https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/blob/dc0f29e5360769aa944fa0f48cecc37512e40bbc/Fall-2026/Assignment2/submissions/Assignment2_sx2434_jx2687/output/formal/passive_benchmarks.csv
[zdev]: https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/blob/dc0f29e5360769aa944fa0f48cecc37512e40bbc/Fall-2026/Assignment2/submissions/Assignment2_XiaoyuZhang_xz3423/output/ablation_dev.csv
[zval]: https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/blob/dc0f29e5360769aa944fa0f48cecc37512e40bbc/Fall-2026/Assignment2/submissions/Assignment2_XiaoyuZhang_xz3423/output/ablation_val.csv
[ztest]: https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/blob/dc0f29e5360769aa944fa0f48cecc37512e40bbc/Fall-2026/Assignment2/submissions/Assignment2_XiaoyuZhang_xz3423/output/ablation_test.csv
[guide]: https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/blob/dc0f29e5360769aa944fa0f48cecc37512e40bbc/Fall-2026/Assignment2/submissions/Assignment2_sx2434_jx2687/output/SOURCES.md
[oldplacebo]: https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/blob/422d9ce20ec6803998a1e0ccdd98aeeac6e09c8f/Fall-2026/Assignment2/submissions/Assignment2_sx2434_jx2687/output/extension/placebo/summary.csv
[afills]: https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/blob/422d9ce20ec6803998a1e0ccdd98aeeac6e09c8f/Fall-2026/Assignment2/submissions/Assignment2_sx2434_jx2687/output/extension/anet/val_counterfactuals.csv
[aci]: https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/blob/422d9ce20ec6803998a1e0ccdd98aeeac6e09c8f/Fall-2026/Assignment2/submissions/Assignment2_sx2434_jx2687/output/extension/anet/val_comparison.csv
[episode]: https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/blob/422d9ce20ec6803998a1e0ccdd98aeeac6e09c8f/Fall-2026/Assignment2/submissions/Assignment2_sx2434_jx2687/reproduction/research/vote_bottleneck_review/nvda_contrast/nvda/audit_dev.py
[gu]: https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/blob/422d9ce20ec6803998a1e0ccdd98aeeac6e09c8f/Fall-2026/Assignment2/submissions/Assignment2_ZeyuGu_zg2556/bonus/path_efficiency/long_run/discovery.py#L12-L52
[merged]: https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/tree/422d9ce20ec6803998a1e0ccdd98aeeac6e09c8f/Fall-2026/Assignment3/submissions/Assignment3_PatrickXiong_sx2434
