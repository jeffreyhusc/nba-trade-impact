"""Pre-trade snapshot features and chronological NBA trade prediction tests."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/history"
OUT = ROOT / "reports"
KEY = ["season", "date", "team"]
BASE = ["pre_margin", "pre_wins"]
CONTEXT = ["season_margin", "recent_opp_margin", "recent_home_share"]
PLAYER = [
    "net_game_score",
    "net_ts",
    "net_creation",
    "net_stops",
    "net_dreb",
    "net_volatility",
    "net_score36",
    "missing_players",
]
FIT = ["fit_shooting", "fit_creation", "fit_rebounding"]
COMPACT = BASE + CONTEXT + ["net_game_score", "fit_total"]
FULL = BASE + CONTEXT + PLAYER + FIT
SETS = {
    "Benchmark": BASE,
    "Context": BASE + CONTEXT,
    "Player": BASE + PLAYER,
    "Fit": BASE + FIT,
    "Player + fit": BASE + PLAYER + FIT,
    "Context + player": BASE + CONTEXT + PLAYER,
    "Compact": COMPACT,
    "Context + Game Score": BASE + CONTEXT + ["net_game_score"],
    "Context + fit": BASE + CONTEXT + ["fit_total"],
    "Full": FULL,
    "Forest": FULL,
    "Boosted": FULL,
}


def ratio(num, den):
    return num / den if den > 0 else np.nan


def snapshot(x):
    s = x.sum(numeric_only=True)
    return dict(
        ts=ratio(s.points, 2 * (s.fieldGoalsAttempted + 0.44 * s.freeThrowsAttempted)),
        efg=ratio(s.fieldGoalsMade + 0.5 * s.threePointersMade, s.fieldGoalsAttempted),
        ast_to=ratio(s.assists, s.turnovers),
        score36=ratio(s.game_score * 36, s.numMinutes),
        pts36=ratio(s.points * 36, s.numMinutes),
        creation=ratio(36 * (s.assists - s.turnovers), s.numMinutes),
        stops=ratio(36 * (s.steals + s.blocks), s.numMinutes),
        dreb=ratio(36 * s.reboundsDefensive, s.numMinutes),
    )


def build(w):
    p = pd.read_csv(DATA / "player_games.csv").sort_values(["date", "gameId"])
    p["game_score"] = (
        p.points
        + 0.4 * p.fieldGoalsMade
        - 0.7 * p.fieldGoalsAttempted
        - 0.4 * (p.freeThrowsAttempted - p.freeThrowsMade)
        + 0.7 * p.reboundsOffensive
        + 0.3 * p.reboundsDefensive
        + p.steals
        + 0.7 * p.assists
        + 0.7 * p.blocks
        - 0.4 * p.foulsPersonal
        - p.turnovers
    )
    g = pd.read_csv(DATA / "games.csv")
    sides = []
    for team, opp in [("home", "away"), ("away", "home")]:
        sides.append(
            g.assign(
                team=g[team],
                opponent=g[opp],
                at_home=int(team == "home"),
                margin=g[team + "_pts"] - g[opp + "_pts"],
            )
        )
    games = pd.concat(sides).sort_values("date")
    players = dict(tuple(p.groupby(["season", "personId"])))
    team_games = p.groupby(["season", "date", "team", "gameId"], as_index=False).sum(
        numeric_only=True
    )
    games = games.merge(team_games, on=KEY + ["gameId"], validate="1:1").sort_values(
        "date"
    )
    assert len(games) == 2 * len(g)
    moves = pd.read_csv(DATA / "moves.csv").dropna(subset=["personId"])
    events = pd.concat(
        [
            moves.assign(team=moves.to_team, sign=1),
            moves.assign(team=moves.from_team, sign=-1),
        ]
    )
    events = events[events.groupby(KEY + ["personId"]).sign.transform("sum") != 0]
    events = dict(tuple(events.groupby(KEY)))
    rows = []
    people = []
    for (year, date), day in w.groupby(["season", "date"]):
        prior = games[(games.season == year) & (games.date < date)]
        team_logs = dict(tuple(prior.groupby("team")))
        margins = prior.groupby("team").margin.mean()
        league = snapshot(prior)
        for r in day.itertuples():
            log = team_logs[r.team]
            recent = log.tail(10)
            assert (
                len(recent) == 10
                and recent.margin.mean() == r.pre_margin
                and (recent.margin > 0).sum() == r.pre_wins
            )
            team = snapshot(log)
            row = dict(
                season=year,
                date=date,
                team=r.team,
                pre_margin=r.pre_margin,
                pre_wins=r.pre_wins,
                season_margin=log.margin.mean(),
                momentum=r.pre_margin - log.margin.mean(),
                recent_opp_margin=recent.opponent.map(margins).mean(),
                recent_home_share=recent.at_home.mean(),
            )
            packages = events[year, date, r.team]
            assert (packages.sign == 1).sum() == r.incoming_count and (
                packages.sign == -1
            ).sum() == r.outgoing_count
            net = {
                k: 0.0
                for k in [
                    "game_score",
                    "ts",
                    "efg",
                    "creation",
                    "stops",
                    "dreb",
                    "volatility",
                    "score36",
                    "pts36",
                ]
            }
            missing = 0
            for player in packages.itertuples():
                history = players.get((year, player.personId), p.iloc[:0])
                history = history[history.date < date]
                assert len(history) == player.prior_games
                info = dict(
                    season=year,
                    date=date,
                    team=r.team,
                    player=player.player,
                    personId=int(player.personId),
                    direction=player.sign,
                    games=len(history),
                )
                if history.empty or history.numMinutes.sum() <= 0:
                    missing += 1
                    people.append(info)
                    continue
                s = snapshot(history)
                s["game_score"] = history.game_score.mean()
                s["volatility"] = history.game_score.tail(10).std(ddof=0)
                minutes = history.numMinutes.sum()
                people.append(
                    dict(**info, **s, minutes=minutes, last_game=history.date.max())
                )
                # Deviations from the league rate, scaled to a player's role and sample.
                weight = minutes / (minutes + 150) * history.numMinutes.mean() / 36
                for k in net:
                    if k in ("game_score", "volatility"):
                        net[k] += player.sign * s[k]
                    elif np.isfinite(s[k]):
                        net[k] += player.sign * weight * (s[k] - league[k])
            assert (
                missing == len(packages) - r.incoming_with_stats - r.outgoing_with_stats
            )
            row.update({"net_" + k: v for k, v in net.items()})
            row["missing_players"] = missing
            for name, k, scale in [
                ("shooting", "efg", 0.03),
                ("creation", "creation", 1),
                ("rebounding", "dreb", 1),
            ]:
                need = max(0, league[k] - team[k]) / scale
                row["need_" + name] = need
                row["fit_" + name] = need * net[k] / scale
            row["fit_total"] = sum(row[c] for c in FIT)
            rows.append(row)
    x = pd.DataFrame(rows)
    assert len(x) == len(w) and np.isfinite(x[FULL + COMPACT]).all().all()
    pd.DataFrame(people).to_csv(OUT / "player_snapshots.csv", index=False)
    x.to_csv(OUT / "advanced_features.csv", index=False)
    return x


def predict(x, w):
    # No outcome or isolation indicator enters the feature matrix.
    df = x.merge(w[KEY + ["margin_change"]], on=KEY, validate="1:1")
    df["actual"] = df.margin_change.gt(0).astype(int)
    runs = []
    for year in range(2016, 2026):
        train = df[df.season < year]
        test = df[df.season == year]
        result = test[KEY + ["actual"]].copy()
        for name, cols in SETS.items():
            scaler = StandardScaler().fit(train[cols])
            if name == "Forest":
                model = RandomForestClassifier(
                    n_estimators=300, min_samples_leaf=10, random_state=4240
                )
            elif name == "Boosted":
                model = GradientBoostingClassifier(
                    n_estimators=60,
                    max_depth=2,
                    learning_rate=0.04,
                    min_samples_leaf=12,
                    random_state=4240,
                )
            else:
                model = LogisticRegression(
                    C=0.25, solver="liblinear", intercept_scaling=10, random_state=4240
                )
            model.fit(scaler.transform(train[cols]), train.actual)
            result[name] = model.predict_proba(scaler.transform(test[cols]))[:, 1]
        runs.append(result)
    old = pd.read_csv(OUT / "predictions.csv").query("target=='Margin'")
    predictions = pd.concat(runs).merge(
        old[KEY + ["actual", "Strength", "All", "nearby"]],
        on=KEY + ["actual"],
        validate="1:1",
    )
    assert len(predictions) == len(old) == 354
    np.testing.assert_allclose(predictions.Strength, predictions.Benchmark, atol=1e-7)
    predictions = predictions.rename(columns={"All": "Original five"}).drop(
        columns="Strength"
    )
    predictions.to_csv(OUT / "advanced_predictions.csv", index=False)
    return predictions


def evaluate(pred):
    names = [*SETS, "Original five"]
    rows = []
    yearly = []
    for sample, t in [("All", pred), ("Isolated", pred[~pred.nearby])]:
        for year, g in t.groupby("season"):
            pairs = g.actual.sum() * (len(g) - g.actual.sum())
            assert pairs > 0
            yearly.append(
                dict(
                    sample=sample,
                    season=year,
                    n=len(g),
                    pairs=pairs,
                    **{k: roc_auc_score(g.actual, g[k]) for k in names},
                )
            )
        s = pd.DataFrame(yearly).query("sample==@sample")
        weight = s.pairs.to_numpy()
        draws = np.random.default_rng(4240).integers(0, len(s), (10000, len(s)))
        for k in names:
            row = dict(
                sample=sample,
                model=k,
                n=len(t),
                auc=np.average(s[k], weights=weight),
                brier=np.mean((t[k] - t.actual) ** 2),
            )
            for ref in ["Benchmark", "Context", "Original five"]:
                delta = (s[k] - s[ref]).to_numpy()
                values = (delta * weight)[draws].sum(1) / weight[draws].sum(1)
                row[ref + "_gain"] = np.average(delta, weights=weight)
                row[ref + "_low"], row[ref + "_high"] = np.quantile(
                    values, [0.025, 0.975]
                )
                row[ref + "_wins"] = int((delta > 0).sum())
            rows.append(row)
    scores = pd.DataFrame(rows)
    assert abs(scores.iloc[0].auc - 0.732238) < 1e-6
    scores.to_csv(OUT / "advanced_scores.csv", index=False)
    pd.DataFrame(yearly).to_csv(OUT / "advanced_seasons.csv", index=False)
    print(scores.iloc[:, :9].round(4).to_string(index=False))


if __name__ == "__main__":
    windows = pd.read_csv(DATA / "trade_windows.csv")
    evaluate(predict(build(windows), windows))


def plot_scores():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = pd.read_csv(OUT / "advanced_seasons.csv").query('sample=="All"')
    scores = (
        pd.read_csv(OUT / "advanced_scores.csv")
        .query('sample=="All"')
        .set_index("model")
    )
    fig, ax = plt.subplots(figsize=(9, 5.5))
    fig.subplots_adjust(left=0.16, right=0.85, top=0.78, bottom=0.17)
    fig.text(
        0.06,
        0.91,
        "Predicting a higher scoring margin after trades",
        size=18,
        weight="bold",
    )
    fig.text(
        0.06,
        0.845,
        "354 team dates   /   Ten games before and after   /   Trained on prior seasons only",
        size=11,
    )
    for j, r in enumerate(s.itertuples()):
        color = "#087464" if r.Compact > r.Benchmark else "#af4734"
        ax.plot([r.Benchmark, r.Compact], [j, j], color=color, lw=2.5)
        ax.scatter(
            r.Benchmark, j, facecolor="white", edgecolor="#465368", s=46, zorder=3
        )
        ax.scatter(r.Compact, j, color=color, s=34, zorder=4)
        ax.text(
            1.03,
            j,
            f"{r.Compact-r.Benchmark:+.3f}",
            transform=ax.get_yaxis_transform(),
            va="center",
            color=color,
        )
    ax.set_yticks(range(len(s)), [f"{y-1}–{y%100:02}" for y in s.season])
    ax.invert_yaxis()
    ax.set_xlabel("Season ROC AUC")
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#e6e7ea")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=7)
    ax.text(1.03, 1.03, "Change", transform=ax.transAxes, weight="bold")
    fig.text(
        0.06,
        0.035,
        f"Open circles   Benchmark {scores.loc['Benchmark','auc']:.3f}      •      Filled circles   Seven features {scores.loc['Compact','auc']:.3f}      •      Overall AUC weighted by pairs",
        size=10,
    )
    fig.savefig(OUT / "advanced_auc.png", dpi=155)


if __name__ == "__main__":
    plot_scores()
