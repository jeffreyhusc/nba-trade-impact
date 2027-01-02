# Trade-day chemistry forecasts

## Data and checks

[Historical NBA play-by-play archives](https://github.com/shufinskiy/nba_data) supply NBA Stats event files for starting years 2010–2024. Raw files are cached in data/raw/pbp. [Coverage](coverage.csv) gives event counts and hashes. The 2019 archive omitted games 21901316–318. The supplemental NBA Stats V3 file supplied those three. Substitution names were matched uniquely within the game roster.

[Team stints](lineups.csv.gz) contain five NBA player IDs and period-clock start and end seconds remaining. Each player's first substitution determines starter status for the period. Other event participants help identify players who stayed in throughout. Reject team-games with inconsistent substitutions, periods without five identified players, or any player whose reconstructed minutes differ from the box score by more than 1.05 minutes. This tolerance accommodates older rounded minutes. Substitution timing and participant errors can remain. Of 35,776 team-games, 35,558 passed. Both teams passed in 17,679 games, one in 200 and neither in nine. All retained periods sum to the regulation or overtime clock length. We retain verified sides independently and exclude failed sides from stint features. Earlier league history, playoff games and non-NBA experience are unavailable.

## Features

[Trade-day chemistry](chemistry.csv) covers 506 team dates. Use verified games among the ten immediately before the date (8–10 available). Retained players exclude outgoing and newly arriving players. Arrival load uses V2 projected minutes based on pre-trade availability. Only observations dated strictly before the trade update teammate histories.

- intact_unit_share measures the fraction of recent lineup seconds with no outgoing player.
- starters_lost averages outgoing players in each opening lineup.
- pair_loss measures the share of the ten teammate pairs per lineup disrupted by departures, weighted by seconds.
- unit_stability sums squared shares of court time by distinct five-player unit.
- familiar_share measures how many newcomer–returner pairs shared prior NBA court time, weighting by projected arrival minutes times returner recent seconds.
- prior_pair_exposure uses that weighted mean of log(1 + historical minutes). [Prior pair links](pair_history.csv) list positive matches. Zero weight gives zero exposure.
- incoming_cohesion sums log(1 + prior minutes) across incoming pairs times the smaller projected minutes divided by 240.
- arrival_load divides total projected incoming minutes by 240.

[Observed overlap](observed_overlap.csv) is retrospective only. It counts actual court minutes with at least one newcomer and three of the five most-used retained players, per verified game. It never enters a trade-day model. None of these measures directly observes trust, coaching, practices or communication.

## Validation and use

The excess outcome subtracts the no-trade forecast from realized mean scoring margin over each phase. Training labels use earlier-season controls, with 2010–11 initializing the control model. Use ten expanding annual splits (2015–16 to 2024–25). Require complete 20-game follow-up and exclude the trade date. All phase targets for 345 held-out team dates were checked against the prior archetype analysis.

V2 uses the original combined input list, including skill match and usage fit. V3 adds eight chemistry proxies. Both use train-only standardization and ridge penalty 100, refit separately per horizon. [Metrics](metrics.csv) include mean absolute error, RMSE, within-season pair-weighted ROC AUC for positive excess, and 10,000 paired whole-season bootstrap draws of the V2 minus model absolute errors. Intervals omit refitting and exploratory model selection uncertainty. Complete uses 318 cases with 10 verified games. Isolated uses 179 without other trade dates in the surrounding window. [Annual results](yearly.csv) and [predictions](predictions.csv) are out of sample. V3 is the excess forecast. projected_margin adds expected no-trade margin. Positive excess need not imply winning or a causal trade effect.

[Final coefficients](model.csv) use original units and all 464 eligible labeled team dates through 2024–25. For later trades construct the same pre-trade columns as [inputs](inputs.csv), then use the following from the project root. This scoring function returns excess points per game. Historical evaluation should use predictions.csv instead of the full-sample fit.

```python
import pandas as pd
import sys
sys.path.insert(0, "experiments/07_chemistry")
from chemistry import forecast
future = pd.read_csv("future_trade_features.csv")
excess_by_horizon = forecast(future)
```
