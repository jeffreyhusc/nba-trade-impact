# 04 · Explaining predictions with SHAP

[All experiments](../../README.md#experiments) · [Data dictionary](../../data/history/README.md) · [Run specification](experiment.json)

**Why did the model make each prediction?** Recent and season-long margin accounted for about 70.5% of absolute SHAP contributions. The model gave Golden State a 39.9% chance of improvement after acquiring Jimmy Butler. The team improved by 16.7 points per game.

![Explaining predictions with SHAP](../../reports/butler_waterfall.png)

## Run independently

After [installing dependencies](../../README.md#setup), run from the repository root.

```bash
python experiments/04_shap/run.py
```

From this folder, use `python run.py`. The runner copies the inputs into a temporary workspace, runs only this experiment and saves a new `runs/<timestamp>/` folder here. Open `outputs/shap_importance.csv` first. The `inputs/` folder contains the exact input snapshots, with the player log compressed where applicable.

## How it works

Refit V1 each season and average the contributions of seven inputs over all 128 subsets. Check that each explanation sums to the saved probability.

Scripts in execution order → [interpret.py](../../interpret.py)

## Input data

| Source | Files |
|---|---|
| data/history | [games.csv](../../data/history/games.csv) · [trade_windows.csv](../../data/history/trade_windows.csv) · [player_games.csv.gz](../../data/history/player_games.csv.gz) |
| reports | [advanced_features.csv](../../reports/advanced_features.csv) · [advanced_predictions.csv](../../reports/advanced_predictions.csv) |

## Reading the results

Start with [shap_importance.csv](../../reports/shap_importance.csv). Find GSW on 2025-02-06 in blockbusters.csv. Add the team and trade contributions in percentage points to the baseline probability multiplied by 100. SHAP explains the prediction, not causality.

**Tables**  
[shap_importance.csv](../../reports/shap_importance.csv) · [shap_values.csv](../../reports/shap_values.csv) · [blockbusters.csv](../../reports/blockbusters.csv)

**Charts**  
[shap_summary.png](../../reports/shap_summary.png) · [blockbuster_shap.png](../../reports/blockbuster_shap.png) · [butler_waterfall.png](../../reports/butler_waterfall.png)
