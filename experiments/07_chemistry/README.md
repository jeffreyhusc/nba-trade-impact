# 07 · V3 · Lineup chemistry

[All experiments](../../README.md#experiments) · [Data dictionary](../../data/history/README.md) · [Run specification](experiment.json)

**Does prior court time help predict performance?** For games 11–20, mean absolute error rose from 4.89 to 4.94 points per game after adding chemistry features. Court time is an imperfect proxy for chemistry.

![V3 · Lineup chemistry](../../reports/v3/comparison.png)

## Run independently

After [installing dependencies](../../README.md#setup), run from the repository root.

```bash
python experiments/07_chemistry/run.py
```

From this folder, use `python run.py`. The runner copies the inputs into a temporary workspace, runs only this experiment and saves a new `runs/<timestamp>/` folder here. Open `outputs/metrics.csv` first. The `inputs/` folder contains the exact input snapshots, with the player log compressed where applicable.

## How it works

Rebuild eight trade-day features from validated five-player stints. Compare ridge models with and without lineup continuity and prior teammate experience. The saved phase outcomes check label consistency.

Scripts in execution order → [chemistry.py](chemistry.py) → [chemistry_plot.py](chemistry_plot.py)

[lineups.py](lineups.py) reconstructs stints from raw play-by-play. The independent run uses the bundled validated stints.

## Input data

| Source | Files |
|---|---|
| data/history | [games.csv](../../data/history/games.csv) · [deals.csv](../../data/history/deals.csv) |
| reports/v2 | [players.csv](../../reports/v2/players.csv) · [controls.csv](../../reports/v2/controls.csv) |
| reports/archetypes | [assignments.csv](../../reports/archetypes/assignments.csv) · [windows.csv](../../reports/archetypes/windows.csv) |
| reports/v3 | [lineups.csv.gz](../../reports/v3/lineups.csv.gz) |

## Reading the results

Start with [metrics.csv](../../reports/v3/metrics.csv). Compare V2 and V3 within the late phase and All sample. The bundled stints cover 35,558 validated team-games. Reconstructing them from raw events is optional.

**Tables**  
[chemistry.csv](../../reports/v3/chemistry.csv) · [inputs.csv](../../reports/v3/inputs.csv) · [metrics.csv](../../reports/v3/metrics.csv) · [model.csv](../../reports/v3/model.csv) · [observed_overlap.csv](../../reports/v3/observed_overlap.csv) · [pair_history.csv](../../reports/v3/pair_history.csv) · [predictions.csv](../../reports/v3/predictions.csv) · [yearly.csv](../../reports/v3/yearly.csv)

**Charts**  
[comparison.png](../../reports/v3/comparison.png)

[Detailed methodology](../../reports/v3/README.md)
