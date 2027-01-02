"""Trade-day lineup features and phase-specific out-of-time validation."""
from collections import Counter, defaultdict
from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

import sys
from pathlib import Path

# Make sibling experiments available when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05_excess"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "06_archetypes"))

from lineups import CACHE, DEST
from excess import DATA, KEY, OUT, MODELS, auc, interval
from archetypes import windows, PHASES

V2 = MODELS["combined"]
CHEM = [
    "intact_unit_share",
    "starters_lost",
    "pair_loss",
    "unit_stability",
    "familiar_share",
    "prior_pair_exposure",
    "incoming_cohesion",
    "arrival_load",
]
FEATURES = {"No excess": [], "V2": V2, "V3": V2 + CHEM, "Chemistry only": CHEM}


def collect():
    games = pd.read_csv(DATA / "games.csv").sort_values("date")
    units = defaultdict(list)
    byday = defaultdict(list)
    yearly = [CACHE / f"stints{year}.csv.gz" for year in range(2011, 2026)]
    archive = DEST / "lineups.csv.gz"
    if all(path.exists() for path in yearly):
        stints = pd.concat(map(pd.read_csv, yearly), ignore_index=True)
        stints.to_csv(archive, index=False)
    else:
        # The published snapshot already contains all validated seasons.
        stints = pd.read_csv(archive)
    assert (stints.start > stints.end).all()
    assert set(games.loc[games.gameId.isin(stints.gameId), "season"]) == set(range(2011, 2026))
    dates = games.set_index("gameId").date.to_dict()
    for gid, team, q, start, end, *ids in stints.itertuples(index=False, name=None):
        assert len(set(ids)) == 5
        row = (tuple(ids), start - end)
        units[gid, team].append(row)
        byday[dates[gid]].append(row)
    return games, units, byday


def chemistry():
    games, units, byday = collect()
    team_games = {
        team: games[(games.home == team) | (games.away == team)]
        for team in games.home.unique()
    }
    packages = pd.read_csv(OUT / "v2/players.csv")
    history = Counter()
    days = iter(sorted(byday))
    next_day = next(days, None)
    records = []
    checks = []
    links = []
    for (date, team), g in packages.groupby(["date", "team"], sort=True):
        # Update teammate histories only when dates strictly precede the trade.
        while next_day and next_day < date:
            for ids, seconds in byday[next_day]:
                for pair in combinations(ids, 2):
                    history[pair] += seconds
            next_day = next(days, None)
        year = int(g.season.iloc[0])
        log = team_games[team]
        log = log[log.season == year]
        last = log[log.date < date].tail(10)
        previous = [units[gid, team] for gid in last.gameId if (gid, team) in units]
        assert len(previous) >= 6, (date, team, len(previous))
        arrivals = g[g.sign == 1].set_index("personId").minutes_proxy.to_dict()
        outgoing = set(g[g.sign == -1].personId)
        rotation = Counter()
        lineup_time = Counter()
        starters = lost_pairs = intact = total = 0
        for stints in previous:
            starters += len(outgoing.intersection(stints[0][0]))
            for ids, sec in stints:
                total += sec
                lineup_time[ids] += sec
                keep = 5 - len(outgoing.intersection(ids))
                if keep == 5:
                    intact += sec
                lost_pairs += sec * (10 - keep * (keep - 1) / 2)
                for i in ids:
                    if i not in outgoing and i not in arrivals:
                        rotation[i] += sec
        core = set(i for i, _ in rotation.most_common(5))
        weighted = known = exposure = cohesion = 0
        for i, mp in arrivals.items():
            for j, sec in rotation.items():
                past = history[tuple(sorted((i, j)))] / 60
                weight = mp * sec
                weighted += weight
                known += weight * (past > 0)
                exposure += weight * np.log1p(past)
                if past > 0:
                    links.append(
                        dict(
                            season=year,
                            date=date,
                            team=team,
                            newcomer=i,
                            returner=j,
                            prior_minutes=past,
                        )
                    )
        for i, j in combinations(arrivals, 2):
            cohesion += min(arrivals[i], arrivals[j]) * np.log1p(
                history[tuple(sorted((i, j)))] / 60
            )
        records.append(
            dict(
                season=year,
                date=date,
                team=team,
                verified_prior_games=len(previous),
                intact_unit_share=intact / total,
                starters_lost=starters / len(previous),
                pair_loss=lost_pairs / (10 * total),
                unit_stability=sum((sec / total) ** 2 for sec in lineup_time.values()),
                familiar_share=known / weighted if weighted else 0,
                prior_pair_exposure=exposure / weighted if weighted else 0,
                incoming_cohesion=cohesion / 240,
                arrival_load=sum(arrivals.values()) / 240,
            )
        )
        # Retrospective only: simultaneous time with at least three retained regulars.
        after = log[log.date > date].head(20)
        for phase, (a, b) in PHASES.items():
            if len(after) < b:
                continue
            observed = [
                units[gid, team]
                for gid in after.gameId.iloc[a:b]
                if (gid, team) in units
            ]
            common = sum(
                sec
                for st in observed
                for ids, sec in st
                if arrivals.keys() & set(ids) and len(core.intersection(ids)) >= 3
            )
            checks.append(
                dict(
                    season=year,
                    date=date,
                    team=team,
                    phase=phase,
                    verified=len(observed),
                    scheduled=b - a,
                    shared_minutes_per_game=common / 60 / len(observed)
                    if observed
                    else np.nan,
                )
            )
    f = pd.DataFrame(records)
    assert len(f) == 506 and np.isfinite(f[CHEM]).all().all()
    f.to_csv(DEST / "chemistry.csv", index=False)
    pd.DataFrame(checks).to_csv(DEST / "observed_overlap.csv", index=False)
    pd.DataFrame(links).to_csv(DEST / "pair_history.csv", index=False)
    print(f.describe().T)
    return f


def backtest(features):
    prior = pd.read_csv(OUT / "archetypes/assignments.csv")
    panel, _ = windows(prior, first_test=2012, save_controls=False)
    df = panel.merge(
        prior[KEY + [k for k in V2 if k not in panel]], on=KEY, validate="1:1"
    ).merge(features, on=KEY, validate="1:1")
    check = df.merge(
        pd.read_csv(OUT / "archetypes/windows.csv")[KEY + list(PHASES)],
        on=KEY,
        suffixes=("", "_old"),
        validate="1:1",
    )
    assert len(check) == 345
    for phase in PHASES:
        np.testing.assert_allclose(check[phase], check[phase + "_old"], atol=1e-9)
    # Fit final excess regressions after fixing the evaluation protocol.
    # Export in original units for scoring without serializing Python objects.
    coefficients = []
    for phase in PHASES:
        cols = FEATURES["V3"]
        final = make_pipeline(StandardScaler(), Ridge(alpha=100)).fit(
            df[cols], df[phase]
        )
        beta = final[-1].coef_ / final[0].scale_
        intercept = final[-1].intercept_ - beta @ final[0].mean_
        coefficients.append(
            dict(phase=phase, intercept=intercept, **dict(zip(cols, beta)))
        )
        np.testing.assert_allclose(
            final.predict(df[cols]), df[cols].to_numpy() @ beta + intercept, atol=1e-10
        )
    pd.DataFrame(coefficients).to_csv(DEST / "model.csv", index=False)
    df[KEY + FEATURES["V3"]].to_csv(DEST / "inputs.csv", index=False)
    frames = []
    for year in range(2016, 2026):
        train = df[df.season < year]
        test = df[df.season == year]
        for phase in PHASES:
            part = test[KEY + ["clean20", "type", "verified_prior_games"]].copy()
            part["phase"] = phase
            part["actual"] = test[phase]
            part["expected"] = test[phase + "_expected"]
            part["actual_margin"] = test[phase + "_margin"]
            part["pre_margin"] = test.pre_margin
            for name, cols in FEATURES.items():
                if not cols:
                    part[name] = 0.0
                    continue
                fit = make_pipeline(StandardScaler(), Ridge(alpha=100))
                fit.fit(train[cols], train[phase])
                part[name] = fit.predict(test[cols])
            part["projected_margin"] = part.expected + part.V3
            frames.append(part)
    pred = pd.concat(frames, ignore_index=True)
    assert len(pred) == 4 * 345 and not pred.duplicated(KEY + ["phase"]).any()
    pred.to_csv(DEST / "predictions.csv", index=False)
    summaries = []
    yearly = []
    for phase, subset in pred.groupby("phase"):
        for y, t in subset.groupby("season"):
            yearly.append(
                dict(
                    phase=phase,
                    season=y,
                    n=len(t),
                    **{k: (t.actual - t[k]).abs().mean() for k in FEATURES},
                )
            )
        for scope, t in [
            ("All", subset),
            ("Isolated", subset[subset.clean20]),
            ("Complete", subset[subset.verified_prior_games == 10]),
        ]:
            for name in FEATURES:
                err = t.actual - t[name]
                gain = (t.actual - t.V2).abs() - err.abs()
                lo, hi = interval(t, gain)
                summaries.append(
                    dict(
                        phase=phase,
                        scope=scope,
                        model=name,
                        n=len(t),
                        mae=err.abs().mean(),
                        rmse=np.sqrt((err**2).mean()),
                        auc=auc(t, "actual", name),
                        gain=gain.mean(),
                        low=lo,
                        high=hi,
                        better_seasons=(gain.groupby(t.season).mean() > 0).sum(),
                    )
                )
    metrics = pd.DataFrame(summaries)
    metrics.to_csv(DEST / "metrics.csv", index=False)
    pd.DataFrame(yearly).to_csv(DEST / "yearly.csv", index=False)
    print(metrics.query('scope=="All" or model=="V3"').round(4).to_string(index=False))


def forecast(frame):
    """Predict excess points/game from trade-day inputs using all seasons through 2025."""
    weights = pd.read_csv(DEST / "model.csv").set_index("phase")
    cols = FEATURES["V3"]
    if not np.isfinite(frame[cols]).all().all():
        raise ValueError("All trade-day features must be finite")
    return (frame[cols] @ weights[cols].T).add(weights.intercept, axis=1)


if __name__ == "__main__":
    backtest(chemistry())
