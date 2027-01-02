# How many games do we need?

**Use game six for an initial read, then update through game ten.** For games 11–20, the average margin model passed the joint screen at every checkpoint from six through ten. At six its AUC was 0.618 and accuracy was 59.1%. At ten those values were 0.662 and 61.7%. The decision remains uncertain for an individual trade. This study concerns short-run team results. It cannot distinguish a trade effect from health, schedules or other changes.

## Use

After running the project through V3, run `python3 experiments/08_forecasting/dynamic.py` and `python3 experiments/08_forecasting/dynamic_plot.py`. The saved probability models also work without rerunning earlier stages. Run `python3 experiments/08_forecasting/trade_update.py 2 -4 12 7 3 -4` from the project root to try six illustrative final margins. Replace them with team points minus opponent points for each completed regular-season game strictly after the trade date, through game 19. Use one team at a time. With no games the model uses the historical success rate.

In Python, start in `experiments/08_forecasting/`, run `import dynamic`, then use `dynamic.predict_margin(margins, target="future10")`. To use trade-day context with the adjusted margin model, call `dynamic.update(context, margins, target)` with a dictionary containing the six named inputs in [baseline.csv](baseline.csv). For the full model, use `dynamic.forecast(frame, target, model="dynamic")` with columns following [checkpoints.csv](checkpoints.csv). Final coefficients in [model.csv](model.csv) use all 464 eligible training and test dates through 2024–25, in original feature units. Use [held-out forecasts](predictions.csv) to study historical trades.

## Outcomes

Success means the observed mean scoring margin exceeds the V2 no-trade forecast for the specified games. We fit separate linear no-trade forecasts for each game position with historical controls and the same V3 inputs and weights. Expectations for every game are frozen at the trade date. Aggregating them reproduced the earlier 20-game and games 11–20 targets. As of game k, only games 1 through k supply updated inputs.

- **future10** always predicts games 11–20, evaluated after 0–10 games. This is the primary measure because the target and team dates stay fixed.
- **remaining** predicts games k+1 through 20 after 0–19 games. As k changes, the target changes. The simple margin model first passed at 3, missed at 4, then passed at 5 through 19.
- **verdict** predicts the whole 20-game result through checkpoint 19. It partially reflects outcomes already observed. Strong performance here cannot establish reliable prediction of future games.

## Validation

The first season initializes control forecasts. Annual test folds run from 2015–16 to 2024–25, always training on earlier seasons. We require 20 subsequent games, leaving 345 held-out team dates, with 179 in the no-nearby-trade check. Each annual training set has its own scaler and L2 logistic models (C = 0.03). [Outcomes](outcomes.csv) are separate from inputs. Future isolation flags only filter evaluations. For each target and checkpoint we compare:

- prior — training success frequency
- static — V3 trade-day inputs
- raw — cumulative average team margin
- score — cumulative average team margin minus forecast
- form — static inputs plus adjusted margin, win rate and home share
- dynamic — form plus observed incoming minutes, minutes with three returning regulars, lineup concentration, incoming starters, newcomer action volume and scoring, and verified lineup coverage. Action volume is field goal attempts plus 0.44 times free throw attempts plus turnovers per team game. Lineup measures use verified team-games only. No verified data is encoded as zero with coverage supplied separately.

[Scores](scores.csv) contain pair-weighted within-season ROC AUC, classification accuracy at 50%, Brier loss and gains against prior. [Season totals](seasons.csv) give the underlying counts. The exploratory screening rule requires AUC ≥ 0.60, a lower 95% AUC bound above 0.50 and a positive Brier improvement. AUC is a ranking measure. AUC 0.60 does not imply 60% classification accuracy.

We resampled ten entire test seasons 10,000 times, retaining the dependence of checkpoints and team dates within seasons. The main joint_pass uses the 95th percentile of the largest absolute AUC deviation across all models and checkpoints for that target and sample. pass_gate uses checkpoints within one model only. Probability-score intervals adjust across checkpoints within that model. The raw-margin comparison was added after inspecting initial results. The joint screen moved the first raw-margin checkpoint from game three to game six. Intervals treat predictions as fixed. Ten seasons, exploratory model selection and a judgment-based AUC threshold limit generalization. No independent future season was available for confirmation.
