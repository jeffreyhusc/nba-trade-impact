# 03 · V1 · Predicting improvement

[All experiments](../../README.md#experiments) · [Data dictionary](../../data/history/README.md) · [Run specification](experiment.json)

**Can player production and roster fit improve predictions?** The seven-feature logistic model reached 0.764 ROC-AUC versus 0.732 for recent team strength. The interval for the gain includes zero.

![V1 · Predicting improvement](../../reports/advanced_auc.png)

## Run independently

After [installing dependencies](../../README.md#setup), run from the repository root.

```bash
python experiments/03_improvement/run.py
```

From this folder, use `python run.py`. The runner copies the inputs into a temporary workspace, runs only this experiment and saves a new `runs/<timestamp>/` folder here. Open `outputs/advanced_scores.csv` first. The `inputs/` folder contains the exact input snapshots, with the player log compressed where applicable.

## How it works

Build player snapshots strictly before the trade. Compare regularized logistic regression, random forests and gradient boosting. The earlier predictions file checks the benchmark on the same teams.

Scripts in execution order → [advanced.py](../../advanced.py)

## Input data

| Source | Files |
|---|---|
| data/history | [games.csv](../../data/history/games.csv) · [moves.csv](../../data/history/moves.csv) · [trade_windows.csv](../../data/history/trade_windows.csv) · [player_games.csv.gz](../../data/history/player_games.csv.gz) |
| reports | [predictions.csv](../../reports/predictions.csv) |

## Reading the results

Start with [advanced_scores.csv](../../reports/advanced_scores.csv). Compare Benchmark, Context and Compact for sample All. The label is whether average margin improved over the previous ten games. AUC measures ranking, not accuracy.

**Tables**  
[advanced_scores.csv](../../reports/advanced_scores.csv) · [advanced_features.csv](../../reports/advanced_features.csv) · [advanced_predictions.csv](../../reports/advanced_predictions.csv) · [advanced_seasons.csv](../../reports/advanced_seasons.csv) · [player_snapshots.csv](../../reports/player_snapshots.csv)

**Charts**  
[advanced_auc.png](../../reports/advanced_auc.png)
