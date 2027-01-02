# 01 · Before and after

[All experiments](../../README.md#experiments) · [Data dictionary](../../data/history/README.md) · [Run specification](experiment.json)

**How do teams perform before and after trades?** Across 506 team trade dates, 53.6% improved over ten games. Average margin rose by 0.58 points per game. A change alone cannot tell us what caused it.

![Before and after](../../reports/trade-impact.png)

## Run independently

After [installing dependencies](../../README.md#setup), run from the repository root.

```bash
python experiments/01_performance/run.py
```

From this folder, use `python run.py`. The runner copies the inputs into a temporary workspace, runs only this experiment and saves a new `runs/<timestamp>/` folder here. Open `outputs/summary.csv` first. The `inputs/` folder contains the exact input snapshots, with the player log compressed where applicable.

## How it works

Compare average point differential over 5, 10 and 20 games on each side of a trade. Exclude the transaction date. Repeat after excluding other nearby transactions.

Scripts in execution order → [eda.py](eda.py)

[collect.py](collect.py) builds the single-season pilot. [history.py](history.py) collects the historical tables. Both are optional when using the bundled data.

## Input data

| Source | Files |
|---|---|
| data/history | [games.csv](../../data/history/games.csv) · [deals.csv](../../data/history/deals.csv) · [trade_windows.csv](../../data/history/trade_windows.csv) |

## Reading the results

Start with [summary.csv](../../reports/summary.csv). Filter to games = 10, scope = all and group = overall. Compare the mean with the median to see how extreme results influence the average.

**Tables**  
[summary.csv](../../reports/summary.csv) · [windows.csv](../../reports/windows.csv)

**Charts**  
[trade-impact.png](../../reports/trade-impact.png)
