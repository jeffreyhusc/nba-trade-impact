# 02 · Five predictors

[All experiments](../../README.md#experiments) · [Data dictionary](../../data/history/README.md) · [Run specification](experiment.json)

**Which of five trade factors predicts improvement?** Recent wins and point differential alone reached 0.732 ROC-AUC for margin improvement. All five groups together reached 0.743.

![Five predictors](../../reports/five-factors.png)

## Run independently

After [installing dependencies](../../README.md#setup), run from the repository root.

```bash
python experiments/02_factors/run.py
```

From this folder, use `python run.py`. The runner copies the inputs into a temporary workspace, runs only this experiment and saves a new `runs/<timestamp>/` folder here. Open `outputs/factor_scores.csv` first. The `inputs/` folder contains the exact input snapshots, with the player log compressed where applicable.

## How it works

Fit separate logistic regressions for scoring, recent team strength, timing, player turnover and franchise. Use the ten-game windows to flag overlapping trades for sensitivity checks.

Scripts in execution order → [factors.py](../../factors.py)

## Input data

| Source | Files |
|---|---|
| data/history | [games.csv](../../data/history/games.csv) · [deals.csv](../../data/history/deals.csv) · [trade_windows.csv](../../data/history/trade_windows.csv) |
| reports | [windows.csv](../../reports/windows.csv) |

## Reading the results

Start with [factor_scores.csv](../../reports/factor_scores.csv). Compare the Strength and All rows for Margin in the All sample. Check the gain interval before interpreting the difference.

**Tables**  
[factor_scores.csv](../../reports/factor_scores.csv) · [factor_groups.csv](../../reports/factor_groups.csv) · [predictions.csv](../../reports/predictions.csv) · [comparisons.csv](../../reports/comparisons.csv)

**Charts**  
[five-factors.png](../../reports/five-factors.png)
