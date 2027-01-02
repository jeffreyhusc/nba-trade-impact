# NBA trade impact prediction

The [15-season dataset and data dictionary](data/history/README.md) cover 2010–11 through 2024–25. Run `python3 experiments/01_performance/history.py` to rebuild the historical files. The original pilot below is separate.

# NBA trade impact pilot · 2024–25

Can we predict the change in a team's average scoring margin over the next ten regular-season games using information available when it trades?

Run `python3 experiments/01_performance/collect.py` offline with Python 3.9+ to rebuild **data/trade_windows.csv**. Run `python3 experiments/01_performance/collect.py --collect` to parse the monthly schedules again. It uses curl for missing pages and caches them under data/raw/2025. The collector checks for 1,230 games and 82 distinct game dates per team.

## Data and scope

- **data/games.csv** contains final scores from [Basketball Reference monthly schedules](https://www.basketball-reference.com/leagues/NBA_2025_games.html), October through April. Excludes the Dec 17 Cup final and games after April 13. BRK, CHO and PHO map to BKN, CHA and PHX.
- **data/moves.csv** is a manually curated input from the [NBA trade tracker](https://www.nba.com/news/2024-25-nba-trade-tracker). Dates follow tracker headings, not player debuts. Local deal IDs group player movements. Excludes draft assets, cash, pick-only deals and the rescinded Williams trade. Overlapping descriptions of the Butler deal are consolidated. KJ Martin's PHI to DET and DET to UTA moves are separate legs. The team summary nets same-day movements. No guarantee of playing time or a roster spot.
- **data/trade_windows.csv** has one row per team and trade date. Incoming and outgoing lists reflect net moves. Each window uses the 10 games strictly before and 10 strictly after the date. Wins are counts. Margin is mean points scored minus points allowed. The target margin_change is post_margin minus pre_margin, in points per game.

## Modeling cautions

Keep post_wins, post_margin, margin_change and other_trade_in_window out of predictors. The last flag marks another recorded trade for the team between the first and last games of the window, including future moves. Check sensitivity to overlapping windows. Injuries, schedule and lineup changes can affect outcomes. These differences do not establish causality.

Before fitting models, add prior seasons, adapt season dates and exclusions, assign stable player IDs and join pre-trade minutes and production. Split by season, keeping each deal together. Compare against predicting zero change.

## Exploratory analysis

Run `python3 experiments/01_performance/eda.py` to reproduce the [season chart and distribution](reports/trade-impact.png), [summaries](reports/summary.csv) and [team windows](reports/windows.csv). The cohort starts with the 506 ten-game team dates. Each horizon requires complete windows. Isolated windows exclude any other date involving the team in deals.csv, including pick-only deals. This stricter definition leaves 317 ten-game observations versus 320 using the original player-only flag. Margin is points scored minus points allowed per game. Changes compare post-trade and pre-trade averages. Team dates may share games or deals, and no adjustment is made for opponent strength, injuries or regression to the mean.

## Which factors predict improvement?

Run `python3 experiments/01_performance/eda.py` followed by `python3 experiments/02_factors/factors.py`. The [chart](reports/five-factors.png) pairs historical rates with predictions evaluated in later seasons. [Group summaries](reports/factor_groups.csv) cover all 506 team dates, counting simultaneous transactions once per team. An unchanged result counts as no improvement.

### Model inputs

- Scoring uses incoming minus outgoing player points per game, summed from season-to-date averages before the trade. Forty-five incomplete rows use the training median and a missingness indicator. A team receiving no players has zero incoming points. This measure omits role changes, defense and fit.
- Strength uses wins and mean scoring margin in the previous ten games.
- Timing uses days remaining, deadline day and the prior six days, based on [NBA deadline history](https://www.nba.com/news/trade-deadline-deals-all-time-history).
- Turnover uses counts of incoming and outgoing players. The descriptive chart groups by incoming count only.
- Franchise uses a separate indicator for each team. Small samples can make the largest historical rates unstable. The scoring groups and the other chart bins are descriptive only.

### Validation

Fixed L2 logistic regressions (C = 0.25) train on 2010–11 through 2014–15 first. Predict the next season, expand training by one season and repeat through 2024–25. All training medians and numeric scales are recomputed inside each fold. The [354 held-out team dates](reports/predictions.csv) appear once per outcome. Scoring margin improvement, more wins and a winning record (at least six wins) each compare ten-game periods or use the ten games after the trade, excluding the trade date.

[Model scores](reports/factor_scores.csv) include ROC AUC weighted by the number of positive-negative pairs within each test season and Brier loss (lower is better). The baseline predicts the training success rate. Isolated and known-scoring samples filter the same predictions to check sensitivity. Isolation depends on subsequent trades and is never a predictor.

The 95% intervals resample the ten held-out seasons 5,000 times using fixed predictions. They reflect variation across those seasons and omit uncertainty from refitting. For each factor, delta bounds describe the full model minus the model omitting that factor. For All they describe the full model minus strength alone. The full model gained 0.011 AUC over strength alone, with a paired interval from −0.022 to +0.047. These results are exploratory.

### Why previous form matters

Previous margin enters the change target with a minus sign. Unusually poor results can rebound even without trades. The [comparison file](reports/comparisons.csv) pairs each eligible team date with a team on the same date without any recorded deal over its window. Among teams within two points of prior margin and one prior win, take the smallest sum of squared differences in those units. The 298 matches use 233 distinct comparison team dates. Before margins average +0.03 and +0.04, respectively. Changes average −0.34 and +0.78. This subset starts stronger than the full sample (−1.43). Comparison teams can repeat and the match ignores injuries, schedules and team strategy. The difference cannot identify a causal trade effect.

## Advanced pre-trade features

Run `python3 experiments/03_improvement/advanced.py` after `experiments/01_performance/history.py`, `experiments/01_performance/eda.py` and `experiments/02_factors/factors.py`. The script validates all 506 team dates, prior player appearance counts and the original benchmark probabilities. Each model uses the same expanding annual splits. [Season chart](reports/advanced_auc.png) · [Scores](reports/advanced_scores.csv) · [Yearly AUC](reports/advanced_seasons.csv) · [Held-out predictions](reports/advanced_predictions.csv).

- [Player snapshots](reports/player_snapshots.csv) use strictly earlier appearances across all teams in the current season. Direction is +1 incoming and −1 outgoing, after netting pass-throughs. Measures include true shooting, effective field goal percentage, assist-to-turnover ratio, per-36 rates, average Hollinger Game Score and its population standard deviation across up to ten recent appearances. No projected roles, injury adjustments or future lineups are available.
- [Team features](reports/advanced_features.csv) contain identifiers and pre-trade values only. Net Game Score is the sum of incoming per-game averages minus outgoing averages. Fifty player-side records lack prior games and contribute zero to sums. The larger player model includes a missing count. No-turnover assist ratios remain undefined in the snapshot and are excluded from models.
- For rate statistics, subtract the league rate through the previous day, weight by minutes per game divided by 36 and shrink by total minutes divided by total minutes plus 150. Undefined rates contribute zero. The fit score sums three interactions. For each, multiply the team's positive shortfall from league average by its signed net player rate above league average. Scale both terms by 0.03 for effective field goal percentage, or 1 per 36 minutes for assists minus turnovers and defensive rebounds. These are heuristic weights. Steals plus blocks are a limited defensive proxy.
- Context adds season margin, mean current-season margin of the last ten opposing teams (weighted by meetings), and home share over those ten games. Recent and season margins jointly encode momentum. Future opponents are omitted because historical schedule snapshots are unavailable.
- Compact adds net Game Score and fit to Context. All logistic regressions use training-only standardization and the benchmark regularization. Full, random forest and scikit-learn gradient boosting use the larger feature set defined in experiments/03_improvement/advanced.py. Isolated scores filter the same predictions by the EDA no-nearby-trade rule. Gain bounds use 10,000 paired resamples of whole test seasons with fixed predictions. They omit training variation and model selection. All ten test seasons have been reviewed during exploration.
- Compact reached 0.7643 ROC AUC versus 0.7322 for the benchmark. Context alone reached 0.7534 and Context plus Game Score reached 0.7634. Fit added less than 0.001 AUC and slightly worsened Brier loss. The comparison estimates predictability of changes, including natural rebounds after bad stretches. It cannot attribute improvements to trades.

## Interpreting the seven-feature model

Run `python3 experiments/04_shap/interpret.py` after `experiments/03_improvement/advanced.py`. It reconstructs each expanding-season fit, checks the predicted probabilities against the saved model outputs, and computes exact interventional SHAP values directly. For every prediction, evaluate all 128 subsets of the seven features. Keep selected values from the team date and supply the remaining columns together from each training row. Average the resulting probabilities and weight each marginal contribution by its Shapley weight. The empty set is the mean model probability over that season's training data. Adding all seven contributions (percentage points divided by 100) recovers the saved prediction to within 1e-9.

- [Global plot](reports/shap_summary.png) and [ranking](reports/shap_importance.csv) use all 354 test rows. Color indicates percentile within a feature. Each share divides the mean absolute contribution by the sum across features. Opposing contributions can cancel. These shares do not partition accuracy or causal impact.
- [All contributions](reports/shap_values.csv) include raw features and observed outcomes. The pp_ columns contain signed probability-point shifts. team_context_pp sums the first five and trade_pp combines Game Score and fit. Neither sum is a simulation of what would have happened without the trade.
- [Case chart](reports/blockbuster_shap.png), [case data](reports/blockbusters.csv) and [Warriors waterfall](reports/butler_waterfall.png) cover selected examples. Dates follow the project transaction log. Only the two featured teams are displayed per case. Appearances use player logs strictly after the transaction date, including reported zero-minute appearances. A blank means no featured incoming star for that row. Nearby trades, multiple deals on the same date and availability complicate attribution.

Recent and season margins overlap. Interventional SHAP can combine values that rarely occur together. Recent margin also enters the improvement target with a minus sign, so its dominance partly reflects the target design and regression to the mean. The model predicts direction over ten games, not magnitude or long-term value.

## Second-generation model

Run `python3 experiments/05_excess/excess.py` after the advanced model and then `python3 experiments/05_excess/excess_plot.py`. See [methods and results](reports/v2/README.md), [chart](reports/v2/excess.png) and [out-of-sample predictions](reports/v2/predictions.csv).

## Trade archetypes and adjustment

After `experiments/05_excess/excess.py`, run `python3 experiments/06_archetypes/archetypes.py`, `python3 experiments/06_archetypes/familiarity.py`, then `python3 experiments/06_archetypes/archetype_plots.py`. [Methods and findings](reports/archetypes/README.md) · [Season comparison](reports/archetypes/archetypes.png) · [Team and player adjustment](reports/archetypes/adjustment.png)

## Third generation: chemistry and lineup continuity

After the V2 and archetype pipelines, run `python3 experiments/07_chemistry/lineups.py`, `python3 experiments/07_chemistry/chemistry.py` and `python3 experiments/07_chemistry/chemistry_plot.py`. The first command downloads missing public play-by-play archives. [V3 methods and scoring](reports/v3/README.md) · [Comparison](reports/v3/comparison.png) · [Held-out results](reports/v3/predictions.csv)

## Dynamic trade forecasts

Run `python3 experiments/08_forecasting/dynamic.py` and `python3 experiments/08_forecasting/dynamic_plot.py` after V3. For a new trade, enter completed game margins in order, for example `python3 experiments/08_forecasting/trade_update.py 2 -4 12 7 3 -4`. [Evaluation and usage](reports/dynamic/README.md) · [Forecast curves](reports/dynamic/forecast_curve.png) · [Backtest scores](reports/dynamic/scores.csv).
