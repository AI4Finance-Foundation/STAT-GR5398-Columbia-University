# Assignment 3

**Enyu Gao** 
**eg3409** 
**Track:** FinRobot Valuation 

## Paper

**Title:** Point-in-Time Valuation as a Filter for Growth-Stock Selection

[Paper](paper.pdf) 
[LaTeX source](paper.tex), [Bibliography](references.bib)


## Relation to Assignment 2

This paper builds on my Assignment 2 FinRobot project.

- [Assignment 2 submission](https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/tree/master/Fall-2026/Assignment2/submissions/Assignment2_EnyuGao_eg3409)
- [Assignment 2 report](https://github.com/AI4Finance-Foundation/STAT-GR5398-Columbia-University/blob/master/Fall-2026/Assignment2/submissions/Assignment2_EnyuGao_eg3409/FinRobot_report.pdf)

The paper retains the original valuation methods, portfolio results, Rank IC, range coverage, and filter comparisons from Assignment 2.


Two analyses are new in this paper. Both scripts and their outputs are included:
- `frictionless.py` — frictionless (no-cost) reference.
- `risk_engine.py` — six-factor risk-engine benchmark.

## Supplementary Analyses

Two additional analyses extend the Assignment 2 evaluation.

- [frictionless.py](scripts/frictionless.py) examines how transaction costs contribute to the return difference between the two portfolios by holding the recorded trades fixed and removing modeled costs.

- [risk_engine.py](scripts/risk_engine.py) evaluates the course-supplied six-factor risk engine as an additional benchmark during development and validation.


## AI assistance

I applied AI tools for rewriting sentences for clarity, removing repetition and informal wording, and ordering content from simple to advanced. 
And I verified each reference that AI suggested. It also checked notation and equations, and pointed out where should be stated more clearly. Finally, it assisted me in checking the draft against the required structure, formatting tables and figures.
