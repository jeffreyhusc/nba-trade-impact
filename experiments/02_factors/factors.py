"""Descriptive groups and expanding-season tests for NBA trade windows."""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import brier_score_loss

root = Path(__file__).resolve().parents[2]
out = root / "reports"
data = root / "data/history"
w = pd.read_csv(data / "trade_windows.csv")
dates = "02-24 03-15 02-21 02-20 02-19 02-18 02-23 02-08 02-07 02-06 03-25 02-10 02-09 02-08 02-06".split()
calendar = {y: f"{y}-{d}" for y, d in enumerate(dates, 2011)}
w["days"] = (pd.to_datetime(w.season.map(calendar)) - pd.to_datetime(w.date)).dt.days
assert w.days.min() == 0
w["net"] = w.incoming_ppg_sum - w.outgoing_ppg_sum
w["missing"] = w.net.isna().astype(int)
w["deadline"] = w.days.eq(0).astype(int)
w["week"] = w.days.between(1, 6).astype(int)
groups = {
    "Scoring": ["net", "missing"],
    "Strength": ["pre_margin", "pre_wins"],
    "Timing": ["days", "deadline", "week"],
    "Turnover": ["incoming_count", "outgoing_count"],
    "Franchise": ["team"],
}
labels = {
    "Scoring": pd.cut(
        w.net,
        [-np.inf, -10, 0, 10, np.inf],
        labels=["Below −10", "−10 to <0", "0 to <10", "10 or more"],
        right=False,
    )
    .cat.add_categories(["Unknown"])
    .fillna("Unknown"),
    "Strength": pd.cut(
        w.pre_margin,
        [-np.inf, -5, 0, 5, np.inf],
        labels=["Below −5", "−5 to <0", "0 to <5", "5 or more"],
        right=False,
    ),
    "Timing": pd.cut(
        w.days,
        [-1, 0, 6, 29, np.inf],
        labels=["Deadline", "1–6 days", "7–29 days", "30+ days"],
    ),
    "Turnover": pd.cut(
        w.incoming_count,
        [-1, 0, 1, 2, np.inf],
        labels=["None", "1 player", "2 players", "3+ players"],
    ),
    "Franchise": w.team,
}
windows = pd.read_csv(out / "windows.csv").query("games==10")
w = w.merge(
    windows[["date", "team", "nearby"]], on=["date", "team"], how="left", validate="1:1"
)
assert len(w) == 506 and w.nearby.notna().all()
w["Margin"] = w.margin_change.gt(0).astype(int)
w["Wins"] = w.post_wins.gt(w.pre_wins).astype(int)
w["Winning record"] = w.post_wins.gt(5).astype(int)
summary = []
for k, v in labels.items():
    for label, f in w.groupby(v, observed=True):
        summary.append(
            dict(
                factor=k,
                label=label,
                n=len(f),
                pre=f.pre_margin.mean(),
                post=f.post_margin.mean(),
                change=f.margin_change.mean(),
                margin=f.Margin.mean(),
                wins=f.Wins.mean(),
            )
        )
pd.DataFrame(summary).to_csv(
    out / "factor_groups.csv", index=False, float_format="%.6f"
)


def design(train, test, cols):
    num = [c for c in cols if c != "team"]
    a = train[num].copy()
    b = test[num].copy()
    if "net" in num:
        med = a.net.median()
        a = a.fillna(med)
        b = b.fillna(med)
    if num:
        scaler = StandardScaler().fit(a)
        x, y = scaler.transform(a), scaler.transform(b)
    else:
        x, y = np.empty((len(a), 0)), np.empty((len(b), 0))
    if "team" in cols:
        teams = pd.get_dummies(train.team, dtype=float)
        x = np.column_stack([x, teams])
        y = np.column_stack(
            [
                y,
                pd.get_dummies(test.team, dtype=float).reindex(
                    columns=teams.columns, fill_value=0
                ),
            ]
        )
    return x, y


allcols = sum(groups.values(), [])
models = {
    **groups,
    "All": allcols,
    **{"Without " + k: [c for c in allcols if c not in v] for k, v in groups.items()},
}
pred = []
for season in range(2016, 2026):
    train = w[w.season < season]
    test = w[w.season == season]
    for target in ["Margin", "Wins", "Winning record"]:
        r = test[["season", "date", "team", "nearby", "missing"]].copy()
        r["target"] = target
        r["actual"] = test[target]
        r["Baseline"] = train[target].mean()
        for key, cols in models.items():
            x, y = design(train, test, cols)
            model = LogisticRegression(
                C=0.25, solver="liblinear", intercept_scaling=10
            ).fit(x, train[target])
            r[key] = model.predict_proba(y)[:, 1]
        pred.append(r)
pred = pd.concat(pred)
pred.to_csv(out / "predictions.csv", index=False)
scores = []
for target, f in pred.groupby("target"):
    for cohort, t in [
        ("All", f),
        ("Isolated", f[~f.nearby]),
        ("Known scoring", f[f.missing == 0]),
    ]:
        for key in ["Baseline", *models]:
            # Compare positive/negative pairs only within the same test season.
            concordance, pairs = 0, 0
            for _, z in t.groupby("season"):
                a = z.loc[z.actual == 1, key].to_numpy()[:, None]
                b = z.loc[z.actual == 0, key].to_numpy()
                concordance += (a > b).sum() + 0.5 * (a == b).sum()
                pairs += a.size * b.size
            scores.append(
                dict(
                    target=target,
                    sample=cohort,
                    model=key,
                    n=len(t),
                    auc=concordance / pairs,
                    brier=brier_score_loss(t.actual, t[key]),
                )
            )
scores = pd.DataFrame(scores)
print(
    scores.query('sample=="All"')
    .pivot(index="model", columns="target", values="auc")
    .round(3)
)
print(scores.query('target=="Margin" and sample=="All"').round(4))

# Comparison on identical calendar dates, using only teams without deals in the window.
games = pd.read_csv(data / "games.csv")
deals = pd.read_csv(data / "deals.csv")
trades = (
    deals.assign(team=deals.teams.str.split("|"))
    .explode("team")
    .groupby("team")
    .date.agg(list)
)
sides = []
for side, other in [("home", "away"), ("away", "home")]:
    sides.append(
        games.assign(
            team=games[side], margin=games[side + "_pts"] - games[other + "_pts"]
        )
    )
candidates = []
for (year, team), log in (
    pd.concat(sides).sort_values("date").groupby(["season", "team"])
):
    dates = log.date.to_numpy()
    margins = log.margin.to_numpy()
    for date in w.loc[w.season == year, "date"].unique():
        i, j = dates.searchsorted(date), dates.searchsorted(date, "right")
        if (
            i < 10
            or j + 10 > len(log)
            or any(dates[i - 10] <= t <= dates[j + 9] for t in trades[team])
        ):
            continue
        before = margins[i - 10 : i]
        after = margins[j : j + 10]
        candidates.append(
            dict(
                date=date,
                other_team=team,
                control_pre=before.mean(),
                control_post=after.mean(),
                control_wins=(before > 0).sum(),
            )
        )
c = pd.DataFrame(candidates)
m = w.merge(c, on="date")
m["gap"] = (m.pre_margin - m.control_pre).abs()
m["distance"] = m.gap**2 + (m.pre_wins - m.control_wins) ** 2
m = (
    m[(m.gap <= 2) & ((m.pre_wins - m.control_wins).abs() <= 1)]
    .sort_values(["distance", "other_team"])
    .drop_duplicates(["date", "team"])
)
m["control_change"] = (m.control_post - m.control_pre).round(1)
m["difference"] = m.margin_change - m.control_change
m.to_csv(out / "comparisons.csv", index=False)
print(
    m.groupby(
        pd.cut(m.pre_margin, [-np.inf, -5, 0, 5, np.inf], right=False), observed=True
    ).agg(
        n=("team", "size"),
        actual=("Margin", "mean"),
        comparison=("control_change", lambda x: (x > 0).mean()),
    )
)
print(
    m[
        ["pre_margin", "control_pre", "margin_change", "control_change", "difference"]
    ].mean(),
    len(m),
    m[["date", "other_team"]].drop_duplicates().shape,
)

# Resample whole test seasons to keep same-date and overlapping outcomes together.
years = np.arange(2016, 2026)
draws = np.random.default_rng(4240).integers(0, len(years), size=(5000, len(years)))
intervals = []
for target, f in pred.groupby("target"):
    assert not f.duplicated(["date", "team"]).any()
    for cohort, t in [("All", f), ("Isolated", f[~f.nearby])]:
        runs = {}
        for name in ["Baseline", *models]:
            numer = []
            denom = []
            for year in years:
                z = t[t.season == year]
                x = z.loc[z.actual == 1, name].to_numpy()[:, None]
                y = z.loc[z.actual == 0, name].to_numpy()
                numer.append((x > y).sum() + 0.5 * (x == y).sum())
                denom.append(x.size * y.size)
            runs[name] = np.array(numer)[draws].sum(1) / np.array(denom)[draws].sum(1)
        for name in [*groups, "All"]:
            lo, hi = np.quantile(runs[name], [0.025, 0.975])
            ref = "Strength" if name == "All" else "Without " + name
            dl, dh = np.quantile(runs["All"] - runs[ref], [0.025, 0.975])
            intervals.append(
                dict(
                    target=target,
                    sample=cohort,
                    model=name,
                    lo=lo,
                    hi=hi,
                    delta_low=dl,
                    delta_high=dh,
                )
            )
scores.merge(pd.DataFrame(intervals), how="left").to_csv(
    out / "factor_scores.csv", index=False, float_format="%.6f"
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

buckets = pd.DataFrame(summary)
fig = plt.figure(figsize=(13, 12), facecolor="#fafaf7")
layout = fig.add_gridspec(
    3,
    3,
    left=0.115,
    right=0.93,
    top=0.855,
    bottom=0.105,
    width_ratios=[1, 1, 1.22],
    height_ratios=[1.3, 1, 1],
    hspace=0.54,
    wspace=0.87,
)
ink = "#172e42"
fig.text(
    0.045,
    0.947,
    "Which NBA trades precede better results?",
    fontsize=25,
    weight="bold",
    color=ink,
)
fig.text(
    0.045,
    0.91,
    "2010–11 to 2024–25    /    506 team dates    /    Success means a higher scoring margin over the next 10 games.",
    fontsize=12,
    color=ink,
)


def setup(ax, title):
    ax.set_facecolor("none")
    ax.spines[:].set_visible(False)
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=ink, pad=14)
    ax.tick_params(length=0, labelsize=10, pad=5, colors=ink)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dfe4e6")


ax = fig.add_subplot(layout[0, :2])
setup(ax, "Predictive performance in later seasons")
sel = (
    scores.merge(pd.DataFrame(intervals))
    .query("sample=='All' and target=='Margin'")
    .sort_values("auc")
)
ax.axvline(0.5, ls="--", color=ink)
for i, r in enumerate(sel.itertuples()):
    color = "#087b6c" if r.lo > 0.5 else "#647687"
    ax.plot([r.lo, r.hi], [i, i], color=color, lw=2)
    ax.scatter(r.auc, i, s=65, color=color, zorder=4)
    ax.text(r.hi + 0.012, i, f"{r.auc:.3f}", va="center", fontsize=10, color=ink)
ax.set_yticks(
    range(len(sel)),
    [{"All": "All five", "Strength": "Pre-trade form"}.get(x, x) for x in sel.model],
)
ax.set_xlim(0.38, 0.91)
ax.set_ylim(-0.6, 5.6)
ax.set_xlabel(
    "ROC AUC   /   0.50 = chance   /   95% season bootstrap intervals", color=ink
)
for k, title, loc in [
    ("Strength", "Pre-trade margin", layout[1, 0]),
    ("Scoring", "Net player PPG", layout[1, 1]),
    ("Timing", "Days to deadline", layout[2, 0]),
    ("Turnover", "Players acquired", layout[2, 1]),
    ("Franchise", "Franchise", layout[:, 2]),
]:
    ax = fig.add_subplot(loc)
    setup(ax, title)
    t = buckets[buckets.factor == k]
    if k == "Franchise":
        t = t.sort_values("margin", ascending=False)
    ax.axvline(w.Margin.mean(), color="#7b8992", ls="--", lw=1.2)
    for i, r in enumerate(t.itertuples()):
        ax.plot([w.Margin.mean(), r.margin], [i, i], lw=2, color="#99aab3")
        ax.scatter(
            r.margin,
            i,
            color="#087b6c" if r.margin > w.Margin.mean() else "#af4932",
            s=47,
            zorder=3,
        )
        ax.text(1.02, i, f"{r.margin:.0%}", va="center", fontsize=10, color=ink)
    ax.set_yticks(range(len(t)), [f"{r.label} ({r.n})" for r in t.itertuples()])
    ax.set_xticks([0.25, 0.5, 0.75])
    ax.set_xlim(0.05, 1.16)
    ax.set_ylim(len(t) - 0.45, -0.55)
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
fig.text(
    0.045,
    0.055,
    "Group charts show improvement rates. Dashed lines mark the overall 53.6% rate. Parentheses show team dates.",
    fontsize=11,
    color=ink,
)
fig.text(
    0.045,
    0.03,
    "AUC uses 354 observations from 2015–16 onward, training only on prior seasons. Before-and-after differences do not establish causality.",
    fontsize=10,
    color=ink,
)
fig.savefig(out / "five-factors.png", dpi=160)
