"""Chronological no-trade forecasts and regression of excess margin change."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

import sys

# Make sibling experiments available when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "03_improvement"))

from advanced import DATA, OUT, KEY

DEST = OUT / "v2"
DEST.mkdir(exist_ok=True)
BASE = [
    "pre_margin",
    "pre_wins",
    "season_margin",
    "recent_opp_margin",
    "recent_home_share",
    "played",
]
OLD = ["net_game_score", "fit_total"]
NEW = [
    "star_gap",
    "replacement_gap",
    "availability_gap",
    "age_gap",
    "experience_gap",
    "skill_coverage",
    "usage_fit",
    "rotation_change",
    "lost_minutes",
    "missing_players",
]
MODELS = {
    "context": BASE,
    "original": BASE + OLD,
    "new_only": NEW,
    "combined": BASE + OLD + NEW,
}


def panels(w):
    games = pd.read_csv(DATA / "games.csv")
    deals = pd.read_csv(DATA / "deals.csv")
    trades = (
        deals.assign(team=deals.teams.str.split("|"))
        .explode("team")
        .groupby("team")
        .date.agg(list)
    )
    logs = pd.concat(
        [
            games.assign(
                team=games[t],
                opp=games[o],
                home_flag=int(t == "home"),
                margin=games[t + "_pts"] - games[o + "_pts"],
            )
            for t, o in [("home", "away"), ("away", "home")]
        ]
    ).sort_values("date")
    groups = dict(tuple(logs.groupby(["season", "team"])))
    rows = []
    for (year, date), day in w.groupby(["season", "date"]):
        margins = (
            logs[(logs.season == year) & (logs.date < date)]
            .groupby("team")
            .margin.mean()
        )
        for team in margins.index:
            l = groups[year, team]
            prior = l[l.date < date]
            before = prior.tail(10)
            after = l[l.date > date].head(10)
            if min(len(before), len(after)) < 10:
                continue
            nearby = [
                d
                for d in trades[team]
                if before.date.iloc[0] <= d <= after.date.iloc[-1]
            ]
            treated = team in day.team.values
            if not treated and nearby:
                continue
            rows.append(
                dict(
                    season=year,
                    date=date,
                    team=team,
                    treated=treated,
                    isolated=not any(d != date for d in nearby),
                    start=before.date.iloc[0],
                    end=after.date.iloc[-1],
                    played=len(prior),
                    pre_margin=before.margin.mean(),
                    pre_wins=(before.margin > 0).sum(),
                    season_margin=margins[team],
                    recent_opp_margin=before.opp.map(margins).mean(),
                    recent_home_share=before.home_flag.mean(),
                    post_margin=after.margin.mean(),
                )
            )
    a = pd.DataFrame(rows)
    treated = a[a.treated].copy()
    controls = a[~a.treated].copy()
    check = treated.merge(
        w, on=KEY + ["pre_margin", "pre_wins", "post_margin"], validate="1:1"
    )
    assert len(check) == len(w) == 506
    # Keep exact dates for matching, downweight repeat game windows for regression.
    controls["weight"] = 1 / controls.groupby(["team", "start", "end"]).date.transform(
        "size"
    )
    controls["expected_post"] = np.nan
    treated["expected_post"] = np.nan
    for y in range(2012, 2026):
        train = controls[controls.season < y]
        model = make_pipeline(StandardScaler(), Ridge(alpha=25))
        model.fit(
            train[BASE],
            train.post_margin,
            ridge__sample_weight=train.weight,
            standardscaler__sample_weight=train.weight,
        )
        for t in [controls, treated]:
            mask = t.season.eq(y)
            t.loc[mask, "expected_post"] = model.predict(t.loc[mask, BASE])
    for t in [treated, controls]:
        t["observed_change"] = t.post_margin - t.pre_margin
        t["expected_change"] = t.expected_post - t.pre_margin
        t["excess"] = t.post_margin - t.expected_post
    controls.to_csv(DEST / "controls.csv", index=False)
    return treated, controls, groups


def player_features(logs):
    path = DATA.parent / "raw/history/Players.csv"
    bio_file = DATA / "trade_bios.csv"
    s = pd.read_csv(OUT / "player_snapshots.csv")
    if path.exists():
        bio = pd.read_csv(path, usecols=["personId", "birthDate", "fromYear"])
        bio[bio.personId.isin(s.personId)].to_csv(bio_file, index=False)
    s = s.merge(pd.read_csv(bio_file), on="personId", how="left", validate="m:1")
    s["age"] = (pd.to_datetime(s.date) - pd.to_datetime(s.birthDate)).dt.days / 365.2425
    s["experience"] = (s.season - 1 - s.fromYear).clip(lower=0)
    assert s.age.between(17, 46).all() and s.experience.notna().all()
    p = pd.read_csv(DATA / "player_games.csv").sort_values("date")
    p["used"] = p.fieldGoalsAttempted + 0.44 * p.freeThrowsAttempted + p.turnovers
    p["stocks"] = p.blocks + p.steals
    # Soft skill profiles: outside shooting, creation, rebounding and disruption.
    skills = ["threePointersMade", "assists", "reboundsTotal", "stocks"]
    fields = ["numMinutes", "used", *skills]
    people = dict(tuple(p.groupby(["season", "personId"])))
    teams = dict(tuple(p.groupby(["season", "team"])))
    records = []
    rotation = {}
    for (year, date), day in s.groupby(["season", "date"]):
        prior = p[(p.season == year) & (p.date < date)]
        sums = prior[fields].sum()
        rates = sums[skills].values / sums.numMinutes
        league_use = sums.used / sums.numMinutes
        for team, group in day.groupby("team"):
            recent = logs[year, team]
            ids = recent.loc[recent.date < date].tail(10).gameId
            team_p = teams[year, team]
            roster = team_p[team_p.gameId.isin(ids)].groupby("personId")[fields].sum()
            retained = roster.drop(
                index=group.loc[group.direction == -1, "personId"], errors="ignore"
            )
            mix = retained[skills].sum().values / (retained.numMinutes.sum() * rates)
            need = np.maximum(1 - mix, 0)
            # Proxy for ball demand among the two highest-volume returning players.
            top = retained.nlargest(2, "used")
            load = top.used.sum() / top.numMinutes.sum() / league_use
            contributions = []
            for r in group.itertuples():
                hist = people.get((year, r.personId), p.iloc[:0])
                hist = hist[hist.date < date]
                assert len(hist) == r.games
                vals = dict(
                    season=year,
                    date=date,
                    team=team,
                    personId=r.personId,
                    player=r.player,
                    sign=r.direction,
                    age=r.age,
                    experience=r.experience,
                    games=r.games,
                )
                avail = mpg = quality = usage = 0.0
                profile = np.zeros(4)
                if r.games and hist.numMinutes.sum() > 0:
                    last = logs[year, hist.team.iloc[-1]]
                    last = last[last.date < date].tail(10)
                    avail = hist.gameId.isin(last.gameId).sum() / len(last)
                    totals = hist[fields].sum()
                    mpg = totals.numMinutes / r.games
                    reliability = totals.numMinutes / (totals.numMinutes + 150)
                    quality = (r.score36 - 8) * reliability
                    usage = totals.used / totals.numMinutes / league_use
                    profile = (
                        totals[skills].values / (totals.numMinutes * rates) - 1
                    ) * reliability
                minutes = mpg * avail
                value = quality * minutes / 36
                vals.update(
                    availability=avail,
                    minutes_proxy=minutes,
                    usage_ratio=usage,
                    above_replacement=value,
                    skill_match=profile.dot(need) * minutes / 36,
                    usage_conflict=max(0, usage - 1) * max(0, load - 1) * minutes / 36,
                )
                vals.update(dict(zip(skills, profile)))
                contributions.append(vals)
            records.extend(contributions)
            # Reallocate a 240-minute game among returnees and incoming players.
            pre_minutes = roster.numMinutes.values / 10
            post_minutes = np.r_[
                retained.numMinutes.values / 10,
                [v["minutes_proxy"] for v in contributions if v["sign"] == 1],
            ]

            def hhi(minutes):
                return np.square(minutes / minutes.sum()).sum()

            rotation[year, date, team] = hhi(post_minutes) - hhi(pre_minutes)
    detail = pd.DataFrame(records)
    detail.to_csv(DEST / "players.csv", index=False)

    def side(z):
        minutes = z.minutes_proxy.sum()
        share = z.minutes_proxy / max(minutes, 1)
        return dict(
            star=z.above_replacement.clip(lower=0).max() if len(z) else 0.0,
            replacement=z.above_replacement.sum(),
            availability=z.availability.sum(),
            age=((z.age - 27) * share).sum(),
            experience=((z.experience - 5) * share).sum(),
            coverage=z.skill_match.sum(),
            conflict=z.usage_conflict.sum(),
            minutes=minutes,
        )

    rows = []
    for (year, date, team), g in detail.groupby(KEY):
        a, b = side(g[g.sign == 1]), side(g[g.sign == -1])
        row = dict(season=year, date=date, team=team)
        for k in ["star", "replacement", "availability", "age", "experience"]:
            row[k + "_gap"] = a[k] - b[k]
        row.update(
            rotation_change=rotation[year, date, team],
            skill_coverage=a["coverage"] - b["coverage"],
            usage_fit=b["conflict"] - a["conflict"],
            lost_minutes=max(0, b["minutes"] - a["minutes"]),
        )
        rows.append(row)
    return pd.DataFrame(rows)


def train(a, x):
    extra = pd.read_csv(OUT / "advanced_features.csv")
    df = a.merge(x, on=KEY, validate="1:1").merge(
        extra[KEY + OLD + ["missing_players"]], on=KEY, validate="1:1"
    )
    assert len(df) == 506 and np.isfinite(df[MODELS["combined"]]).all().all()
    assert df.excess.isna().equals(df.season.eq(2011))
    df.to_csv(DEST / "features_and_targets.csv", index=False)
    results = []
    coefs = []
    for y in range(2016, 2026):
        train = df[(df.season < y) & df.excess.notna()]
        test = df[df.season == y].copy()
        test["zero"] = 0.0
        test["historical_mean"] = train.excess.mean()
        for k, cols in MODELS.items():
            model = make_pipeline(StandardScaler(), Ridge(alpha=100))
            model.fit(train[cols], train.excess)
            test[k] = model.predict(test[cols])
            coefs.extend(
                dict(season=y, model=k, feature=f, coefficient=v)
                for f, v in zip(cols, model[-1].coef_)
            )
        results.append(test)
    pd.DataFrame(coefs).to_csv(DEST / "coefficients.csv", index=False)
    pred = pd.concat(results).merge(
        pd.read_csv(OUT / "advanced_predictions.csv")[KEY + ["Compact", "nearby"]],
        on=KEY,
        validate="1:1",
    )
    assert len(pred) == 354 and (pred.nearby != pred.isolated).all()
    pred["predicted_change"] = pred.expected_change + pred.combined
    pred.to_csv(DEST / "predictions.csv", index=False)
    return pred


def auc(t, outcome, score):
    total = 0
    pairs = 0
    for _, z in t.groupby("season"):
        positive = z[outcome].gt(0)
        n = positive.sum() * (~positive).sum()
        if n:
            total += n * roc_auc_score(positive, z[score])
            pairs += n
    return total / pairs


def interval(t, values):
    s = (
        pd.DataFrame({"year": t.season, "v": values})
        .groupby("year")
        .v.agg(["sum", "size"])
    )
    draw = np.random.default_rng(4240).integers(0, len(s), (10000, len(s)))
    v = s["sum"].values[draw].sum(1) / s["size"].values[draw].sum(1)
    return np.quantile(v, [0.025, 0.975])


def compare(pred, c):
    # Post-outcome diagnostic only. No control outcomes used at prediction time.
    z = pred.merge(c, on=["season", "date"], suffixes=("", "_c"))
    z["form_gap"] = (z.pre_margin - z.pre_margin_c).abs()
    z["quality_gap"] = (z.season_margin - z.season_margin_c).abs()
    z["distance"] = (
        z.form_gap**2 + z.quality_gap**2 + (z.pre_wins - z.pre_wins_c) ** 2
    )
    z = z[
        (z.form_gap <= 3)
        & (z.quality_gap <= 3)
        & ((z.pre_wins - z.pre_wins_c).abs() <= 2)
    ]
    z = z.sort_values(["distance", "team_c"]).drop_duplicates(KEY)
    z["difference_in_changes"] = z.observed_change - z.observed_change_c
    z["adjusted_difference"] = z.excess - z.excess_c
    z.to_csv(DEST / "matched.csv", index=False)
    return z


def evaluate(pred, c):
    scores = []
    estimates = []
    raw = []
    annual = []
    matches = compare(pred, c)
    for scope, t in [("All", pred), ("Isolated", pred[pred.isolated])]:
        for k in ["zero", "historical_mean", *MODELS]:
            err = t.excess - t[k]
            gain = t.excess.abs() - err.abs()
            low, high = interval(t, gain)
            scores.append(
                dict(
                    scope=scope,
                    model=k,
                    n=len(t),
                    mae=err.abs().mean(),
                    rmse=np.sqrt((err**2).mean()),
                    auc=auc(t, "excess", k),
                    mae_gain_vs_zero=gain.mean(),
                    low=low,
                    high=high,
                )
            )
        m = matches[matches.isolated] if scope == "Isolated" else matches
        for sample, cols in [
            (t, ["observed_change", "expected_change", "excess", "combined"]),
            (m, ["difference_in_changes", "adjusted_difference"]),
        ]:
            for name in cols:
                lo, hi = interval(sample, sample[name])
                estimates.append(
                    dict(
                        scope=scope,
                        measure=name,
                        n=len(sample),
                        mean=sample[name].mean(),
                        low=lo,
                        high=hi,
                    )
                )
        for k in ["Compact", "expected_change", "predicted_change"]:
            raw.append(dict(scope=scope, model=k, raw_auc=auc(t, "observed_change", k)))
        for y, g in t.groupby("season"):
            annual.append(
                dict(
                    scope=scope,
                    season=y,
                    n=len(g),
                    excess=g.excess.mean(),
                    mae_zero=g.excess.abs().mean(),
                    mae_combined=(g.excess - g.combined).abs().mean(),
                )
            )
    pd.DataFrame(raw).to_csv(DEST / "raw_auc.csv", index=False)
    pd.DataFrame(annual).to_csv(DEST / "season_results.csv", index=False)
    validation = c[c.season >= 2016].drop_duplicates(["team", "start", "end"])
    for k in ["excess", "observed_change"]:
        lo, hi = interval(validation, validation[k])
        estimates.append(
            dict(
                scope="No trade",
                measure=k,
                n=len(validation),
                mean=validation[k].mean(),
                low=lo,
                high=hi,
            )
        )
    validation.to_csv(DEST / "baseline_check.csv", index=False)
    for name, rows in [("metrics", scores), ("estimates", estimates)]:
        table = pd.DataFrame(rows)
        print(table.round(3).to_string(index=False))
        table.to_csv(DEST / (name + ".csv"), index=False)


def run():
    w = pd.read_csv(DATA / "trade_windows.csv")
    a, c, logs = panels(w)
    a.to_csv(DEST / "targets.csv", index=False)
    x = player_features(logs)
    x.to_csv(DEST / "packages.csv", index=False)
    pred = train(a, x)
    evaluate(pred, c)


if __name__ == "__main__":
    run()
