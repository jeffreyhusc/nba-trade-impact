# NBA trade impact prediction

**How soon after a trade can we tell whether a team will beat expectations?** I studied 296 in-season NBA trades from 2010–11 through 2024–25. I tracked each team's performance after the deal, updating the forecast after every game.

The first useful signal appeared after **six games**. Average scoring margin through game six predicted whether a team would beat its expected scoring margin in games 11–20 with **0.618 ROC-AUC** and **59.1% accuracy**. By game ten, those numbers rose to **0.662** and **61.7%**. Adding lineup and chemistry features did little to improve the forecast.

![Forecast performance by number of games observed](reports/dynamic/forecast_curve.png)

## Experiments

Pick any experiment. Each folder contains its Python scripts, run instructions and links to its input tables, published results and charts. **Start with 03** to reproduce the 0.764 ROC-AUC result, or **08** to study when a forecast becomes useful.

| Experiment | Research question | Run from the project root |
|---|---|---|
| [01 · Before and after](experiments/01_performance/) | How do teams perform before and after trades? | `python run_experiment.py 01` |
| [02 · Five predictors](experiments/02_factors/) | Which of five trade factors predicts improvement? | `python run_experiment.py 02` |
| [03 · V1 · Predicting improvement](experiments/03_improvement/) | Can player production and roster fit improve predictions? | `python run_experiment.py 03` |
| [04 · Explaining predictions with SHAP](experiments/04_shap/) | Why did the model make each prediction? | `python run_experiment.py 04` |
| [05 · V2 · Performance above expectations](experiments/05_excess/) | Do teams beat a no-trade forecast? | `python run_experiment.py 05` |
| [06 · Trade types and player adjustment](experiments/06_archetypes/) | Which trade types outperform expectations? | `python run_experiment.py 06` |
| [07 · V3 · Lineup chemistry](experiments/07_chemistry/) | Does prior court time help predict performance? | `python run_experiment.py 07` |
| [08 · V4 · Game-by-game forecasts](experiments/08_forecasting/) | How soon can we forecast games 11–20? | `python run_experiment.py 08` |

## Setup

Clone the entire repository once. Shared data lives in [data/history](data/history/) and saved intermediate tables live in [reports](reports/). No API keys, manual extraction or earlier runs are required. Use Python 3.9–3.12.

```bash
git clone https://github.com/jeffreyhusc/nba-trade-impact.git
cd nba-trade-impact
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_experiment.py
python run_experiment.py 03
```

On Windows, activate with `.venv\Scripts\activate`. The last command runs only experiment 03. You can also enter any experiment folder and run `python run.py`.

Each successful run creates `experiments/<experiment>/runs/<timestamp>/` with separate **inputs/** and **outputs/** folders. The runner reads the files declared in each `experiment.json` and never replaces the published tables. For example, compare your new `outputs/advanced_scores.csv` with the [published scores](reports/advanced_scores.csv). Results may vary slightly by library version.

Individual runs always use the shared snapshots. To propagate changed inputs across experiments, follow the [full rebuild](#reproduce-the-results) instead.

## Try a forecast

To score six example games with the saved model, run `python experiments/08_forecasting/trade_update.py 2 -4 12 7 3 -4` after setup. Each number is the team's final score minus its opponent's score, starting with the first game after the trade. The estimated probability of beating expectations in games 11–20 is **52.3%**.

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
python experiments/01_performance/eda.py
python experiments/02_factors/factors.py
python experiments/03_improvement/advanced.py
python experiments/04_shap/interpret.py
python experiments/05_excess/excess.py
python experiments/05_excess/excess_plot.py
python experiments/06_archetypes/archetypes.py
python experiments/06_archetypes/familiarity.py
python experiments/06_archetypes/archetype_plots.py
python experiments/07_chemistry/lineups.py
python experiments/07_chemistry/chemistry.py
python experiments/07_chemistry/chemistry_plot.py
python experiments/08_forecasting/dynamic.py
python experiments/08_forecasting/dynamic_plot.py
```

To collect the historical tables from their sources instead of extracting the bundled log, run `python experiments/01_performance/history.py`. The earlier single-season pilot uses `python experiments/01_performance/collect.py`.
