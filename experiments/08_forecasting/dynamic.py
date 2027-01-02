"""Time-ordered probability forecasts of excess scoring margin."""
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.special import expit

import sys
from pathlib import Path

# Make sibling experiments available when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "06_archetypes"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "07_chemistry"))

from archetypes import windows
from chemistry import FEATURES, DATA, KEY, OUT, DEST

D = OUT / "dynamic"
D.mkdir(exist_ok=True)
PRE = FEATURES["V3"]
FORM = ["observed_excess", "win_rate", "home_share"]
LIVE = [
    "arrival_minutes",
    "shared_minutes",
    "actual_stability",
    "new_starts",
    "arrival_usage",
    "arrival_points",
    "verified_fraction",
]
TARGETS = ["future10", "remaining", "verdict"]


def snapshots():
    original = pd.read_csv(OUT / "archetypes/assignments.csv")
    phase = {f"g{i}": (i - 1, i) for i in range(1, 21)}
    z, logs = windows(
        original,
        first_test=2012,
        save_controls=False,
        extra_phases=phase,
        export_baseline=D / "baseline.csv",
    )
    z = z.merge(
        pd.read_csv(DEST / "inputs.csv"),
        on=KEY,
        suffixes=("", "_inputs"),
        validate="1:1",
    )
    assert len(z) == 464
    for k in PRE:
        if k + "_inputs" in z:
            np.testing.assert_allclose(z[k], z[k + "_inputs"])
    # Frozen at trade time. Linearity of the baseline makes the mean identical
    # to the existing V3 phase-level no-trade forecasts.
    expected = z[[k + "_expected" for k in phase]].values
    actual = z[[k + "_margin" for k in phase]].values
    np.testing.assert_allclose((actual - expected).mean(axis=1), z.overall, atol=1e-9)
    np.testing.assert_allclose(
        (actual - expected)[:, 10:].mean(axis=1), z.late, atol=1e-9
    )
    players = pd.read_csv(OUT / "v2/players.csv")
    packages = dict(tuple(players.groupby(KEY)))
    boxes = pd.read_csv(DATA / "player_games.csv")
    boxes["actions"] = (
        boxes.fieldGoalsAttempted + 0.44 * boxes.freeThrowsAttempted + boxes.turnovers
    )
    stats = {
        (r.team, r.gameId, r.personId): (r.numMinutes, r.points, r.actions)
        for r in boxes[
            ["team", "gameId", "personId", "numMinutes", "points", "actions"]
        ].itertuples(index=False)
    }
    stints = defaultdict(list)
    for gid, tm, period, start, end, *ids in pd.read_csv(
        DEST / "lineups.csv.gz"
    ).itertuples(index=False, name=None):
        stints[tm, gid].append((tuple(ids), start - end))
    rows = []
    outcomes = []
    for pos, r in enumerate(z.itertuples()):
        yr, day, tm = r.season, r.date, r.team
        ids = yr, day, tm
        m = packages[ids]
        arrival = set(m[m.sign == 1].personId)
        departing = set(m[m.sign == -1].personId)
        log = logs[yr, tm]
        past = log[log.date < day].tail(10)
        rotation = Counter()
        for gid in past.gameId:
            for lineup, duration in stints[tm, gid]:
                for p in lineup:
                    if p not in arrival | departing:
                        rotation[p] += duration
        core = {i for i, _ in rotation.most_common(5)}
        schedule = log[log.date > day].head(20).reset_index(drop=True)
        np.testing.assert_allclose(schedule.margin, actual[pos])
        base = {k: getattr(r, k) for k in KEY + PRE}
        oncourt = Counter()
        observed = wins = home = mp = points = used = overlap = starts = verified = 0
        for k in range(20):
            past_date = day if k == 0 else schedule.date.iloc[k - 1]
            assert past_date < schedule.date.iloc[k]
            duration = sum(oncourt.values())
            rows.append(
                dict(
                    **base,
                    k=k,
                    as_of=past_date,
                    raw_margin=actual[pos, :k].mean() if k else 0.0,
                    observed_excess=observed / max(k, 1),
                    win_rate=wins / max(k, 1),
                    home_share=home / max(k, 1),
                    arrival_minutes=mp / max(k, 1),
                    shared_minutes=overlap / 60 / max(verified, 1),
                    actual_stability=sum((v / duration) ** 2 for v in oncourt.values()),
                    new_starts=starts / max(verified, 1),
                    arrival_usage=used / max(k, 1),
                    arrival_points=points / max(k, 1),
                    verified_fraction=verified / max(k, 1),
                )
            )
            delta = actual[pos] - expected[pos]
            outcomes.append(
                dict(
                    zip(KEY, ids),
                    k=k,
                    isolated=r.clean20,
                    remaining_from=schedule.date.iloc[k],
                    future10=delta[10:].mean() if k <= 10 else np.nan,
                    remaining=delta[k:].mean(),
                    verdict=delta.mean(),
                )
            )
            # Only now reveal game k+1. All next-checkpoint features are cumulative.
            game = schedule.iloc[k]
            observed += delta[k]
            wins += int(game.margin > 0)
            home += int(game.home == tm)
            for p in arrival:
                minutes, pts, acts = stats.get((tm, game.gameId, p), (0, 0, 0))
                mp += minutes
                points += pts
                used += acts
            units = stints[tm, game.gameId]
            if units:
                verified += 1
                starts += len(arrival.intersection(units[0][0]))
                for lineup, sec in units:
                    oncourt[lineup] += sec
                    if (
                        arrival.intersection(lineup)
                        and len(core.intersection(lineup)) >= 3
                    ):
                        overlap += sec
    f = pd.DataFrame(rows)
    y = pd.DataFrame(outcomes)
    assert len(f) == 9280 and (f.as_of < y.remaining_from).all()
    f.to_csv(D / "checkpoints.csv", index=False)
    y.to_csv(D / "outcomes.csv", index=False)
    return f.merge(y, on=KEY + ["k"], validate="1:1")


SPECS = {
    "prior": [],
    "static": PRE,
    "raw": ["raw_margin"],
    "score": ["observed_excess"],
    "form": PRE + FORM,
    "dynamic": PRE + FORM + LIVE,
}


def estimate(frame, target, k):
    x = frame[frame.k == k]
    years = x.season.to_numpy()
    y = (x[target] > 0).to_numpy().astype(int)
    table = x[KEY + ["as_of", "isolated", "remaining_from"]].copy()
    table["target"] = target
    table["k"] = k
    table["success"] = y
    w = []
    for name, columns in SPECS.items():
        features = x[columns].to_numpy()
        forecast = np.zeros(len(y))
        for year in range(2016, 2027):
            past = years < year
            test = years == year
            if not columns or (k == 0 and name in ("score", "raw")):
                if year == 2026 and name in ("score", "raw"):
                    prob = y[past].mean()
                    w.append(
                        dict(
                            model=name,
                            target=target,
                            k=k,
                            intercept=np.log(prob / (1 - prob)),
                            observed_excess=0.0,
                            raw_margin=0.0,
                        )
                    )
                forecast[test] = y[past].mean()
                continue
            scale = StandardScaler().fit(features[past])
            fit = LogisticRegression(C=0.03, solver="lbfgs", max_iter=500, tol=1e-8)
            fit.fit(scale.transform(features[past]), y[past])
            if year == 2026:
                if name in ("dynamic", "raw", "score"):
                    beta = fit.coef_[0] / scale.scale_
                    intercept = fit.intercept_[0] - scale.mean_ @ beta
                    w.append(
                        dict(
                            model=name,
                            target=target,
                            k=k,
                            intercept=intercept,
                            **dict(zip(columns, beta)),
                        )
                    )
                    np.testing.assert_allclose(
                        expit(features @ beta + intercept),
                        fit.predict_proba(scale.transform(features))[:, 1],
                    )
            else:
                forecast[test] = fit.predict_proba(scale.transform(features[test]))[
                    :, 1
                ]
        table[name] = forecast
    return table[years >= 2016], w


def fit_all(frame):
    parts = []
    weights = []
    for target in TARGETS:
        for k in range(11 if target == "future10" else 20):
            t, w = estimate(frame, target, k)
            parts.append(t)
            weights.extend(w)
    p = pd.concat(parts, ignore_index=True)
    assert len(p) == 345 * 51 and not p.duplicated(KEY + ["target", "k"]).any()
    assert (p[p.k == 0].dynamic - p[p.k == 0].static).abs().max() < 1e-6
    p.to_csv(D / "predictions.csv", index=False)
    pd.DataFrame(weights).to_csv(D / "model.csv", index=False)
    return p


def forecast(frame, target, model="score"):
    """Probability from the model fit through 2024-25. Expects checkpoint columns."""
    co = (
        pd.read_csv(D / "model.csv")
        .query("target==@target and model==@model")
        .set_index("k")
    )
    weights = co.loc[frame.k]
    cols = SPECS[model]
    assert np.isfinite(frame[cols]).all().all()
    return expit(
        (frame[cols].to_numpy() * weights[cols].to_numpy()).sum(1)
        + weights.intercept.to_numpy()
    )


def predict_margin(margins, target="future10"):
    """Enter completed game margins in order, excluding the transaction day."""
    k = len(margins)
    if target not in TARGETS or k > (10 if target == "future10" else 19):
        raise ValueError("Invalid target or game count")
    if np.ndim(margins) != 1 or not np.isfinite(margins).all():
        raise ValueError("Enter a sequence of finite scoring margins")
    return float(
        forecast(
            pd.DataFrame([dict(k=k, raw_margin=np.mean(margins) if k else 0.0)]),
            target,
            "raw",
        )[0]
    )


def update(context, margins, target="future10"):
    """For a new trade, supply six trade-day context values and sequential scoring margins."""
    baseline = pd.read_csv(D / "baseline.csv").set_index("phase")
    k = len(margins)
    if target not in TARGETS or k > (10 if target == "future10" else 19):
        raise ValueError("Forecast horizon is no longer available at this checkpoint")
    cols = baseline.columns.drop("intercept")
    x = np.array([context[c] for c in cols], float)
    if not np.isfinite(x).all() or not np.isfinite(margins).all():
        raise ValueError("Finite team inputs and game margins required")
    b = baseline.loc[[f"g{i+1}" for i in range(k)]]
    excess = (
        np.mean(np.array(margins) - b[cols].values @ x - b.intercept.values)
        if k
        else 0.0
    )
    return float(forecast(pd.DataFrame([dict(k=k, observed_excess=excess)]), target)[0])


def summarize(p):
    rows = []
    seasons = []
    for scope, base in [("All", p), ("Isolated", p[p.isolated])]:
        for (target, k, year), g in base.groupby(["target", "k", "season"]):
            positive = g.success == 1
            for name in SPECS:
                a = g.loc[positive, name].values[:, None]
                b = g.loc[~positive, name].values
                seasons.append(
                    dict(
                        scope=scope,
                        target=target,
                        k=k,
                        season=year,
                        model=name,
                        n=len(g),
                        positive=positive.sum(),
                        pairs=a.size * b.size,
                        concordance=(a > b).sum() + 0.5 * (a == b).sum(),
                        loss=((g[name] - g.success) ** 2).sum(),
                        correct=((g[name] >= 0.5) == positive).sum(),
                    )
                )
    s = pd.DataFrame(seasons)
    s.to_csv(D / "seasons.csv", index=False)
    draws = np.random.default_rng(4240).multinomial(10, [0.1] * 10, size=10000)
    for (scope, target), t in s.groupby(["scope", "target"]):

        def array(model, col):
            return (
                t[t.model == model]
                .pivot(index="season", columns="k", values=col)
                .to_numpy()
            )

        pairs = array("prior", "pairs")
        n = array("prior", "n")
        sums = n.sum(0)
        deviations = []
        for model in SPECS:
            ranks = array(model, "concordance")
            deviations.append(
                np.abs(
                    (draws @ ranks) / (draws @ pairs) - ranks.sum(0) / pairs.sum(0)
                ).max(1)
            )
        joint = np.quantile(np.max(deviations, axis=0), 0.95)
        for name in SPECS:
            rank = array(name, "concordance")
            loss = array(name, "loss")
            auc = rank.sum(0) / pairs.sum(0)
            brier = loss.sum(0) / sums
            gain = array("prior", "loss") - loss
            skill = gain.sum(0) / sums
            auc_boot = (draws @ rank) / (draws @ pairs)
            gain_boot = (draws @ gain) / (draws @ n)
            # Simultaneous bands over checkpoints within each outcome and model.
            half = np.quantile(abs(auc_boot - auc).max(1), 0.95)
            bg = np.quantile(abs(gain_boot - skill).max(1), 0.95)
            win = (gain > 0).sum(0)
            for k in range(len(auc)):
                rows.append(
                    dict(
                        scope=scope,
                        target=target,
                        model=name,
                        k=k,
                        n=sums[k],
                        auc=auc[k],
                        joint_lower=max(0, auc[k] - joint),
                        joint_upper=min(1, auc[k] + joint),
                        joint_pass=auc[k] >= 0.60
                        and auc[k] - joint > 0.5
                        and skill[k] > 0,
                        lower=max(0, auc[k] - half),
                        upper=min(1, auc[k] + half),
                        brier=brier[k],
                        brier_gain=skill[k],
                        gain_lower=skill[k] - bg,
                        gain_upper=skill[k] + bg,
                        seasons_won=win[k],
                        accuracy=array(name, "correct")[:, k].sum() / sums[k],
                        pass_gate=auc[k] >= 0.60
                        and auc[k] - half > 0.5
                        and skill[k] > 0,
                    )
                )
    scores = pd.DataFrame(rows)
    scores.to_csv(D / "scores.csv", index=False)
    print(
        scores.query("model=='dynamic' and scope=='All'")[
            [
                "target",
                "k",
                "auc",
                "lower",
                "brier_gain",
                "gain_lower",
                "seasons_won",
                "accuracy",
                "pass_gate",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    return scores


if __name__ == "__main__":
    summarize(fit_all(snapshots()))
