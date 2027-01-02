# 05 · V2 · Performance above expectations

[All experiments](../../README.md#experiments) · [Data dictionary](../../data/history/README.md) · [Run specification](experiment.json)

**Do teams beat a no-trade forecast?** Across 354 test observations, teams improved by 0.49 points per game versus 0.50 expected. Injuries, schedules and baseline error also affect this difference.

![V2 · Performance above expectations](../../reports/v2/excess.png)

## Run independently

After [installing dependencies](../../README.md#setup), run from the repository root.

```bash
python experiments/05_excess/run.py
```

From this folder, use `python run.py`. The runner copies the inputs into a temporary workspace, runs only this experiment and saves a new `runs/<timestamp>/` folder here. Open `outputs/estimates.csv` first. The `inputs/` folder contains the exact input snapshots, with the player log compressed where applicable.

## How it works

Fit ridge regression on historical windows without trades. Subtract the expected scoring margin from the actual margin, then predict that difference using team and trade features.

Scripts in execution order → [excess.py](../../excess.py) → [excess_plot.py](../../excess_plot.py)

## Input data

| Source | Files |
|---|---|
| data/history | [games.csv](../../data/history/games.csv) · [deals.csv](../../data/history/deals.csv) · [trade_windows.csv](../../data/history/trade_windows.csv) · [player_games.csv.gz](../../data/history/player_games.csv.gz) · [trade_bios.csv](../../data/history/trade_bios.csv) |
| reports | [advanced_features.csv](../../reports/advanced_features.csv) · [advanced_predictions.csv](../../reports/advanced_predictions.csv) · [player_snapshots.csv](../../reports/player_snapshots.csv) |

## Reading the results

Start with [estimates.csv](../../reports/v2/estimates.csv). Compare observed_change, expected_change and excess for All. In metrics.csv compare combined with zero. Lower mean absolute error is better.

**Tables**  
[baseline_check.csv](../../reports/v2/baseline_check.csv) · [coefficients.csv](../../reports/v2/coefficients.csv) · [controls.csv](../../reports/v2/controls.csv) · [estimates.csv](../../reports/v2/estimates.csv) · [features_and_targets.csv](../../reports/v2/features_and_targets.csv) · [matched.csv](../../reports/v2/matched.csv) · [metrics.csv](../../reports/v2/metrics.csv) · [packages.csv](../../reports/v2/packages.csv) · [players.csv](../../reports/v2/players.csv) · [predictions.csv](../../reports/v2/predictions.csv) · [raw_auc.csv](../../reports/v2/raw_auc.csv) · [season_results.csv](../../reports/v2/season_results.csv) · [targets.csv](../../reports/v2/targets.csv)

**Charts**  
[excess.png](../../reports/v2/excess.png)

[Detailed methodology](../../reports/v2/README.md)
