# NBA trade impact prediction

**How soon after a trade can we tell whether a team will beat expectations?** I studied 296 in-season NBA trades from 2010–11 through 2024–25. I tracked each team's performance after the deal, updating the forecast after every game.

The first useful signal appeared after **six games**. Average scoring margin through game six predicted whether a team would beat its expected scoring margin in games 11–20 with **0.618 ROC-AUC** and **59.1% accuracy**. By game ten, those numbers rose to **0.662** and **61.7%**. Adding lineup and chemistry features did little to improve the forecast.

![Forecast performance by number of games observed](reports/dynamic/forecast_curve.png)

## Try a forecast

Use Python 3 and run these commands from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python trade_update.py 2 -4 12 7 3 -4
```

Each number is the team's final score minus its opponent's score, in order, starting with the first regular-season game after the trade date. These six example games give a **52.3%** chance of beating expectations in games 11–20. The saved model works offline.

## Study design

I used 17,888 games and reconstructed lineups from play-by-play records. Multiple moves by one team on the same date count as one observation. The dynamic evaluation covers 345 team trade dates across ten annual holdouts. Each forecast uses training seasons earlier than its test season.

I kept games 11–20 separate from the first ten games used for updates. I looked for an AUC of at least 0.60, a simultaneous lower confidence bound above 0.50 and a Brier score below the historical baseline. Game six is an exploratory finding. Injuries, schedule changes and other roster moves can all affect the outcome, so this analysis cannot isolate the causal effect of a trade.

## Explore the analysis

- [Data sources and coverage](data/history/README.md)
- [Initial models, SHAP explanations and blockbuster trades](METHODOLOGY.md)
- [Performance relative to a no-trade forecast](reports/v2/README.md)
- [Trade archetypes and player adjustment](reports/archetypes/README.md)
- [Lineup reconstruction and chemistry](reports/v3/README.md)
- [Game-by-game validation and uncertainty](reports/dynamic/README.md)

## Reproduce the results

The player game log is compressed. Extract it once before running the analysis scripts. The full rebuild downloads play-by-play archives during lineup reconstruction. The raw cache stays local.

```bash
gzip -dk data/history/player_games.csv.gz
python eda.py
python factors.py
python advanced.py
python interpret.py
python excess.py
python excess_plot.py
python archetypes.py
python familiarity.py
python archetype_plots.py
python lineups.py
python chemistry.py
python chemistry_plot.py
python dynamic.py
python dynamic_plot.py
```

To collect the historical tables from their sources instead of extracting the bundled log, run `python history.py`. The earlier single-season pilot uses `python collect.py`.
