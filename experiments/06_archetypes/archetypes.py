"""Discover team-side trade types without outcomes. Evaluate later seasons."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge

import sys
from pathlib import Path

# Make sibling experiments available when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05_excess"))

from excess import DEST, BASE, KEY, DATA, OUT
from threadpoolctl import threadpool_limits

SAVE = OUT / "archetypes"
SAVE.mkdir(exist_ok=True)
FEATURES = ["in_minutes", "out_minutes", "in_count", "out_count", "star_gap", "age_gap"]


def cluster():
    p = pd.read_csv(DEST / "players.csv")
    x = pd.read_csv(DEST / "features_and_targets.csv")
    for prefix, sign in [("in", 1), ("out", -1)]:
        side = p[p.sign == sign].groupby(KEY).minutes_proxy.agg(["sum", "size"])
        x = x.join(
            side.rename(
                columns={"sum": prefix + "_minutes", "size": prefix + "_count"}
            ),
            on=KEY,
        )
    x[FEATURES] = x[FEATURES].fillna(0)
    x["in_count"] = x.in_count.astype(int)
    x["out_count"] = x.out_count.astype(int)
    dev = x.season < 2016
    raw = x[FEATURES]
    scaler = StandardScaler().fit(raw[dev])
    z = scaler.transform(raw)
    a = z[dev]
    scores = []
    with threadpool_limits(limits=1):
        for k in range(2, 8):
            km = KMeans(n_clusters=k, random_state=4240, n_init=50).fit(a)
            ari = []
            rng = np.random.default_rng(4240)
            for _ in range(40):
                b = a[rng.choice(len(a), int(0.8 * len(a)), replace=False)]
                fit = KMeans(n_clusters=k, random_state=4240, n_init=10).fit(b)
                ari.append(adjusted_rand_score(km.labels_, fit.predict(a)))
            scores.append(
                dict(
                    k=k,
                    silhouette=silhouette_score(a, km.labels_),
                    stability=np.median(ari),
                    smallest=np.bincount(km.labels_).min(),
                )
            )
            x[f"k{k}"] = km.predict(z)
    pd.DataFrame(scores).to_csv(SAVE / "selection.csv", index=False)
    print(pd.DataFrame(scores))
    return x


NAMES = [
    "Small exchanges",
    "Rotation additions",
    "Rotation reductions",
    "Major reshuffles",
]
PHASES = {"early": (0, 5), "middle": (5, 10), "late": (10, 20), "overall": (0, 20)}


def label(x):
    # Infer names from development centroids so cluster ID permutations don't matter.
    train = x[x.season < 2016]
    g = train.groupby("k4")[FEATURES].mean()
    size = g.in_minutes + g.out_minutes
    mapping = {
        size.idxmin(): NAMES[0],
        size.idxmax(): NAMES[3],
        g.star_gap.idxmax(): NAMES[1],
        g.star_gap.idxmin(): NAMES[2],
    }
    assert len(mapping) == 4
    x["type"] = x.k4.map(mapping)
    big = train.groupby("k2").in_minutes.mean().idxmax()
    x["broad"] = np.where(x.k2 == big, "Large", "Small")
    x["sample"] = np.where(x.season < 2016, "Discovery", "Test")
    g = x.groupby(["sample", "type"])
    g[FEATURES].mean().assign(n=g.size()).to_csv(SAVE / "profiles.csv")
    info = pd.read_csv(DATA / "trade_windows.csv")[KEY + ["incoming", "outgoing"]]
    x = x.merge(info, on=KEY, validate="1:1")
    x.to_csv(SAVE / "assignments.csv", index=False)
    return x


def windows(
    x, first_test=2016, save_controls=True, extra_phases=None, export_baseline=None
):
    phases = {**PHASES, **(extra_phases or {})}
    games = pd.read_csv(DATA / "games.csv")
    log = pd.concat(
        [
            games.assign(team=games[t], margin=games[t + "_pts"] - games[o + "_pts"])
            for t, o in [("home", "away"), ("away", "home")]
        ]
    ).sort_values("date")
    logs = dict(tuple(log.groupby(["season", "team"])))
    d = pd.read_csv(DATA / "deals.csv")
    dates = (
        d.assign(team=d.teams.str.split("|"))
        .explode("team")
        .groupby("team")
        .date.agg(list)
    )
    rows = []
    for r in pd.concat([x, pd.read_csv(DEST / "controls.csv")]).itertuples():
        schedule = logs[r.season, r.team]
        after = schedule[schedule.date > r.date].head(20)
        if len(after) < 20:
            continue
        isolated = not any(
            r.start <= dt <= after.date.iloc[-1] and dt != r.date
            for dt in dates[r.team]
        )
        if not r.treated and not isolated:
            continue
        assert np.isclose(after.margin.iloc[:10].mean(), r.post_margin)
        row = {k: getattr(r, k) for k in KEY + BASE + ["treated", "start"]}
        row.update(end20=after.date.iloc[-1], clean20=isolated)
        for key, (i, j) in phases.items():
            row[key + "_margin"] = after.margin.iloc[i:j].mean()
        rows.append(row)
    panel = pd.DataFrame(rows)
    results = []
    for y in range(first_test, 2027 if export_baseline else 2026):
        train = panel[(panel.season < y) & ~panel.treated]
        w = 1 / train.groupby(["team", "start", "end20"]).date.transform("size")
        test = panel[panel.season == y].copy()
        cols = [k + "_margin" for k in phases]
        model = make_pipeline(StandardScaler(), Ridge(alpha=25))
        model.fit(
            train[BASE],
            train[cols],
            standardscaler__sample_weight=w,
            ridge__sample_weight=w,
        )
        if y == 2026:
            beta = model[-1].coef_ / model[0].scale_
            intercept = model[-1].intercept_ - beta @ model[0].mean_
            coef = pd.DataFrame(beta, columns=BASE, index=list(phases))
            coef["intercept"] = intercept
            np.testing.assert_allclose(
                train[BASE].values @ beta.T + intercept,
                model.predict(train[BASE]),
                atol=1e-10,
            )
            coef.to_csv(export_baseline, index_label="phase")
            break
        for k, pred in zip(phases, model.predict(test[BASE]).T):
            test[k + "_expected"] = pred
            test[k] = test[k + "_margin"] - pred
        test["shift"] = test.late - test.early
        results.append(test)
    t = pd.concat(results)
    np.testing.assert_allclose(
        t.overall, (t.early + t.middle + 2 * t.late) / 4, atol=1e-9
    )
    if save_controls:
        t[~t.treated].drop_duplicates(["team", "start", "end20"]).to_csv(
            SAVE / "control_check.csv", index=False
        )
    z = t[t.treated].merge(
        x[KEY + ["type", "broad", "incoming", "outgoing", "excess"]],
        on=KEY,
        validate="1:1",
    )
    return z, logs


def adaptation(t, logs):
    incoming = pd.read_csv(DEST / "players.csv").query("sign==1")
    incoming = dict(tuple(incoming.groupby(KEY)))
    p = pd.read_csv(DATA / "player_games.csv").sort_values("date")
    p["gs"] = (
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
    players = dict(tuple(p.groupby(["season", "personId"])))
    details = []
    team = []
    for r in t.itertuples():
        key = r.season, r.date, r.team
        schedule = logs[r.season, r.team]
        ids = schedule[schedule.date > r.date].gameId.head(20).to_numpy()
        mins = np.zeros(20)
        if key in incoming:
            for m in incoming[key].itertuples():
                a = players.get((r.season, m.personId), p.iloc[:0])
                prior = a[a.date < r.date]
                assert len(prior) == m.games
                new = a[(a.team == r.team) & a.gameId.isin(ids) & (a.numMinutes > 0)]
                mins += (
                    new.set_index("gameId")
                    .numMinutes.reindex(ids, fill_value=0)
                    .to_numpy()
                )
                q = dict(zip(KEY, key))
                q.update(
                    type=r.type,
                    player=m.player,
                    personId=m.personId,
                    appearances=len(new),
                    debut_game=np.where(ids == new.gameId.iloc[0])[0][0] + 1
                    if len(new)
                    else np.nan,
                )
                for name, s in [
                    ("prior", prior),
                    ("first5", new.iloc[:5]),
                    ("next5", new.iloc[5:10]),
                ]:
                    minutes = s.numMinutes.sum()
                    q[name + "_minutes"] = minutes
                    q[name + "_gs36"] = 36 * s.gs.sum() / minutes if minutes else np.nan
                    q[name + "_mpg"] = s.numMinutes.mean()
                details.append(q)
        team.append({k + "_mpg": mins[i:j].mean() for k, (i, j) in PHASES.items()})
    a = pd.DataFrame(details)
    # Paired comparison: same players, same number of appearances, nontrivial minutes.
    a["paired"] = (
        (a.appearances >= 10)
        & (a.prior_minutes >= 100)
        & (a.first5_minutes >= 50)
        & (a.next5_minutes >= 50)
    )
    a.to_csv(SAVE / "arrivals.csv", index=False)
    t = t.join(pd.DataFrame(team, index=t.index))
    t.to_csv(SAVE / "windows.csv", index=False)
    return t, a


def describe(df, by, metrics, scope):
    rows = []
    for name, g in df.groupby(by):
        for k in metrics:
            years = g.groupby("season")[k].agg(["size", "sum", "mean"])
            draws = np.random.default_rng(4240).integers(
                0, len(years), (10000, len(years))
            )
            values = years["sum"].values[draws].sum(1) / years["size"].values[
                draws
            ].sum(1)
            lo, hi = np.quantile(values, [0.025, 0.975])
            rows.append(
                dict(
                    scope=scope,
                    group=name,
                    metric=k,
                    n=len(g),
                    mean=g[k].mean(),
                    median=g[k].median(),
                    positive_rate=(g[k] > 0).mean(),
                    seasons=len(years),
                    positive_seasons=(years["mean"] > 0).sum(),
                    low=lo,
                    high=hi,
                )
            )
    return rows


def summarize(x, t, a):
    rows = []
    for scope, frame in [
        ("All", t),
        ("Isolated", t[t.clean20]),
        ("Played", t[t.overall_mpg > 0]),
    ]:
        rows += describe(frame, "type", [*PHASES, "shift"], scope)
    rows += describe(t, "broad", [*PHASES, "shift"], "Two clusters")
    rows += describe(x[x.season >= 2016], "type", ["excess"], "Original 10")
    a = a[a.paired].copy()
    a["change"] = a.next5_gs36 - a.first5_gs36
    rows += describe(a, "type", ["change"], "Paired players")
    rows += describe(
        a.assign(all_players="All"), "all_players", ["change"], "Paired players"
    )
    df = pd.DataFrame(rows)
    df.to_csv(SAVE / "summary.csv", index=False)
    t.groupby(["type", "season"])[[*PHASES, "shift"]].mean().join(
        t.groupby(["type", "season"]).size().rename("n")
    ).to_csv(SAVE / "seasons.csv")
    print(
        df.query(
            "metric in ['overall','change','excess'] or (metric=='shift' and scope=='All')"
        )
        .round(2)
        .to_string(index=False)
    )
    print(
        t.groupby("type")[["early", "middle", "late", "early_mpg", "late_mpg"]].mean()
    )
    print(a.groupby("type")[["prior_gs36", "first5_gs36", "next5_gs36"]].mean())
    print(a[["prior_gs36", "first5_gs36", "next5_gs36"]].mean())


if __name__ == "__main__":
    x = label(cluster())
    z, logs = windows(x)
    t, a = adaptation(z, logs)
    summarize(x, t, a)
