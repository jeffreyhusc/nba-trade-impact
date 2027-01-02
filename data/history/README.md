# NBA trades and performance, 2010–11 through 2024–25

Start with **trade_windows.csv** for team outcomes and **coverage.csv** for row counts. Season is the ending year. All dates are calendar dates from the respective sources. Use these files together, without appending the overlapping pilot.

## Files and joins

- **games.csv** has one row per regular-season game. Match gameId to **player_games.csv**. Franchise codes use current abbreviations, including NJN → BKN, NOH → NOP, BRK → BKN, CHO → CHA and PHO → PHX.
- **player_games.csv** contains individual box scores for both teams. The key is gameId plus personId. Rows with missing minutes and no points are omitted. Reported zeros are retained because older minutes can be rounded. Treat numMinutes as approximate. Team comes from the home indicator and schedule because some source team identifiers are missing.
- **deals.csv** lists trade dates, local deal IDs, participants and counts of player links. Includes pick-only deals. No pick valuations, cash amounts or contract terms. Dates fall between opening night and the last regular-season game inclusive. Offseason transactions are outside the pilot design.
- **moves.csv** links deal_id to a player or draft-rights movement. bref_id identifies the source profile. personId joins the NBA statistics. Matching uses normalized names and curated exceptions. Unmatched links, including overseas rights, retain blank personId and are excluded from performance windows. A linked player with zero prior_games has no earlier appearance that season. Prior averages use all of that player's teams strictly before the trade date. Missing production is left blank.
- **trade_windows.csv** groups linked moves by team and date, netting same-day pass-throughs. Split deal_ids on | to join deals. Requires ten games strictly before and ten strictly after, within the same season. Incoming and outgoing PPG sums are blank if any player on that side lacks pre-trade stats. Totals describe individual production, not expected team scoring.

Predict margin_change (post minus pre average scoring margin in points per game). Exclude post_wins, post_margin, margin_change and other_trade_in_window from predictors. The last flag uses future information to mark overlapping trades. Split by season and keep entire deals together. Injuries, roster decisions and schedule changes complicate causal interpretation.

## Sources and checks

Run `python3 experiments/01_performance/history.py` from the project root with the dependencies in requirements.txt and curl. It caches inputs under data/raw/history. The underlying public datasets can change.

- [Historical NBA data and player box scores](https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores) supplies Games.csv and PlayerStatistics.csv. Regular-season NBA game IDs select games. Checks include expected game totals per season, unique keys, both teams' scoring totals and comparison with the 2024–25 pilot schedule.
- [Basketball Reference transactions](https://www.basketball-reference.com/leagues/NBA_2025_transactions.html) for each ending year supply trades. Excludes players listed only as later draft selections and the voided January 2022 Detroit–Denver trade. The Fox–LaVine trade is dated February 3, 2025 here versus February 2 in the NBA tracker pilot, changing three team-date keys.
- Three score corrections follow player sums and published box scores for [Memphis 91](https://www.basketball-reference.com/boxscores/201010290DAL.html), [Indiana 102](https://www.basketball-reference.com/boxscores/201203200IND.html) and [Phoenix 102](https://www.basketball-reference.com/boxscores/201801280HOU.html).
