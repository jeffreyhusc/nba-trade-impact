# 08 · V4 · Game-by-game forecasts

[All experiments](../../README.md#experiments) · [Data dictionary](../../data/history/README.md) · [Run specification](experiment.json)

**How soon can we forecast games 11–20?** Average margin first passed the exploratory screen after game six. AUC reached 0.662 and accuracy reached 61.7% after ten games across 345 held-out team dates.

![V4 · Game-by-game forecasts](../../reports/dynamic/forecast_curve.png)

## Run independently

After [installing dependencies](../../README.md#setup), run from the repository root.

```bash
python experiments/08_forecasting/run.py
```

From this folder, use `python run.py`. The runner copies the inputs into a temporary workspace, runs only this experiment and saves a new `runs/<timestamp>/` folder here. Open `outputs/scores.csv` first. The `inputs/` folder contains the exact input snapshots, with the player log compressed where applicable.

## How it works

Train logistic models after each game. Compare average margin with adjusted performance and lineup features. For future10, every checkpoint predicts the same unseen games 11–20.

Scripts in execution order → [dynamic.py](dynamic.py) → [dynamic_plot.py](dynamic_plot.py)

Run `python trade_update.py 2 -4 12 7 3 -4` from this folder to score a sample using [the saved model](trade_update.py).

## Input data

| Source | Files |
|---|---|
| data/history | [games.csv](../../data/history/games.csv) · [deals.csv](../../data/history/deals.csv) · [player_games.csv.gz](../../data/history/player_games.csv.gz) |
| reports/v2 | [players.csv](../../reports/v2/players.csv) · [controls.csv](../../reports/v2/controls.csv) |
| reports/archetypes | [assignments.csv](../../reports/archetypes/assignments.csv) |
| reports/v3 | [inputs.csv](../../reports/v3/inputs.csv) · [lineups.csv.gz](../../reports/v3/lineups.csv.gz) |

## Reading the results

Start with [scores.csv](../../reports/dynamic/scores.csv). Filter to All, future10 and raw. Compare k = 6 with k = 10 and inspect joint_pass. The verdict target counts games already observed, so its score answers a different question.

**Tables**  
[baseline.csv](../../reports/dynamic/baseline.csv) · [checkpoints.csv](../../reports/dynamic/checkpoints.csv) · [model.csv](../../reports/dynamic/model.csv) · [outcomes.csv](../../reports/dynamic/outcomes.csv) · [predictions.csv](../../reports/dynamic/predictions.csv) · [scores.csv](../../reports/dynamic/scores.csv) · [seasons.csv](../../reports/dynamic/seasons.csv)

**Charts**  
[forecast_curve.png](../../reports/dynamic/forecast_curve.png)

[Detailed methodology](../../reports/dynamic/README.md)
