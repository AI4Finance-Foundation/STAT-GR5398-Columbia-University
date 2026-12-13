# Evaluating a Point-in-Time Valuation Filter for Machine-Learning Growth Stock Selection

**Author:** Xiaoyu Zhang (xz3423)  
**Course:** STAT GR5398, Columbia University, Fall 2026  
**Track:** Valuation / FinRobot

## Paper

[Paper (PDF)](paper.pdf) · [LaTeX source](paper.tex) · [References](references.bib)

I tested whether a fundamental valuation filter improves a machine-ranked growth-stock portfolio. Under full exposure, adding the frozen filter changed cumulative return by −4.43 percentage points in development, +1.51 in validation, and −2.14 on the held-out test.

## Prior work and supporting outputs

- [Assignment 1: NVDA valuation reconciliation](../../../Assignment1/FinRobot/submissions/Assignment1_XiaoyuZhang_xz3423/experiments/part2_valuation/native_engine_reconciliation/). This audit reproduced the FinRobot valuation of $80.9846 per share and evaluated 25 revenue and margin scenarios.
- [Assignment 2: frozen valuation module and reproduction instructions](../../../Assignment2/submissions/Assignment2_XiaoyuZhang_xz3423/). The [saved outputs](../../../Assignment2/submissions/Assignment2_XiaoyuZhang_xz3423/output/) include the portfolio comparisons, threshold sensitivity results, and annual replacement diagnostics.

## Additional analyses

The original peer-P/E filter returned 103.66% in development. A second peer benchmark matched the multi-method filter's removal count at each of 261 weekly rebalances and returned 212.44%. The multi-method filter returned 221.59%, compared with 226.02% for selection alone.

A paired circular block bootstrap used 695 daily return pairs from the saved test equity curves, 5,000 replications, and seed 5398. With 10-trading-day blocks, the Sharpe difference (filtered minus selection only) was +0.0139, with a 95% percentile interval of [−0.2522, +0.2933]. I also checked 5- and 20-day blocks.

## Compilation

Run `latexmk -pdf paper.tex` from this directory with IEEEtran and BibTeX installed. Keep the figures at the paths referenced in the source.

## AI-tool disclosure

I used ChatGPT to help revise my paper and LaTeX code, and to assist with running the analysis script. I wrote the initial draft of the paper, developed and executed the analysis script locally, and interpreted its output.