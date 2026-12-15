# A Two-Vote Valuation Filter for Growth Stocks

**Patrick Xiong** (UNI `sx2434`)<br>
Department of Statistics, Columbia University<br>
STAT GR5398 · Fall 2026 · Assignment 3<br>
**Track** · Valuation / FinRobot

[Paper](paper.pdf) · [LaTeX source](paper.tex) · [Equations and algorithms](technical.tex) · [Bibliography](references.bib) · [Figures](figures/) · [Tables](tables/)

## Comparison

Portfolio A ranks growth stocks using the course scores. B first excludes a stock when its prior close exceeds the upper valuation estimates of at least two methods. Both portfolios use the same cash reserve and trading costs.

| Period | Net CAGR A → B | Maximum loss A → B | Loss reduction | Calmar A → B |
|---|---:|---:|---:|---:|
| Development | 26.71% → 21.25% | 32.99% → 34.46% | −1.47 pp | 0.810 → 0.616 |
| Validation | −3.20% → 1.77% | 42.52% → 34.10% | +8.42 pp | −0.075 → 0.052 |
| Holdout | 42.84% → 41.37% | 30.53% → 27.75% | +2.78 pp | 1.403 → 1.491 |

Loss is the magnitude of maximum drawdown. The [benchmark table](tables/comparison.csv) reports signed drawdowns. The [changes](tables/changes.csv), [drawdown windows](tables/windows.csv) and [Calmar calculations](tables/calmar_check.csv) use the same A/B comparison. The [ANET execution study](tables/anet_week.csv) uses a separate weighted strategy and reuses validation data after the official test.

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

[The Assignment 2 output guide][guide] describes how the files were produced. The archive links above point to a fixed revision of the course repository.

## Build the paper

Run the following command in this directory with pdfLaTeX, BibTeX and latexmk installed.

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error paper.tex
```

The figures and table inputs are included. Building the PDF requires no market data, API credentials or backtest.

## AI tool disclosure

I used ChatGPT/Codex and Claude to help me translate, draft and edit wording, format LaTeX and check numbers. The experiments come from my Assignment 1 and 2 work, and the investment judgments are all my own.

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
