# 06 · Trade types and player adjustment

[All experiments](../../README.md#experiments) · [Data dictionary](../../data/history/README.md) · [Run specification](experiment.json)

**Which trade types outperform expectations?** Rotation additions averaged +0.07 points per game above forecast over 20 games. All four groups had uncertainty intervals spanning zero.

![Trade types and player adjustment](../../reports/archetypes/archetypes.png)

## Run independently

After [installing dependencies](../../README.md#setup), run from the repository root.

```bash
python experiments/06_archetypes/run.py
```

From this folder, use `python run.py`. The runner copies the inputs into a temporary workspace, runs only this experiment and saves a new `runs/<timestamp>/` folder here. Open `outputs/summary.csv` first. The `inputs/` folder contains the exact input snapshots, with the player log compressed where applicable.

## How it works

Fit K-means on the first five seasons without outcomes. Compare four groups in later seasons across games 1–5, 6–10 and 11–20. Track newcomer appearances separately.

Scripts in execution order → [archetypes.py](../../archetypes.py) → [familiarity.py](../../familiarity.py) → [archetype_plots.py](../../archetype_plots.py)

## Input data

| Source | Files |
|---|---|
| data/history | [games.csv](../../data/history/games.csv) · [deals.csv](../../data/history/deals.csv) · [trade_windows.csv](../../data/history/trade_windows.csv) · [player_games.csv.gz](../../data/history/player_games.csv.gz) |
| reports/v2 | [players.csv](../../reports/v2/players.csv) · [features_and_targets.csv](../../reports/v2/features_and_targets.csv) · [controls.csv](../../reports/v2/controls.csv) |

## Reading the results

Start with [summary.csv](../../reports/archetypes/summary.csv). Filter to scope All and metric overall. Compare group sizes and intervals. Then use shared_summary.csv to compare calendar games with games involving returning regulars.

**Tables**  
[arrivals.csv](../../reports/archetypes/arrivals.csv) · [assignments.csv](../../reports/archetypes/assignments.csv) · [control_check.csv](../../reports/archetypes/control_check.csv) · [profiles.csv](../../reports/archetypes/profiles.csv) · [seasons.csv](../../reports/archetypes/seasons.csv) · [selection.csv](../../reports/archetypes/selection.csv) · [shared_games.csv](../../reports/archetypes/shared_games.csv) · [shared_pairs.csv](../../reports/archetypes/shared_pairs.csv) · [shared_summary.csv](../../reports/archetypes/shared_summary.csv) · [summary.csv](../../reports/archetypes/summary.csv) · [windows.csv](../../reports/archetypes/windows.csv)

**Charts**  
[adjustment.png](../../reports/archetypes/adjustment.png) · [archetypes.png](../../reports/archetypes/archetypes.png)

[Detailed methodology](../../reports/archetypes/README.md)
