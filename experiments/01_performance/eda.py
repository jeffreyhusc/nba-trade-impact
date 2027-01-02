"""Run python3 eda.py after history.py. All comparisons are descriptive."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[2]
data = root / "data/history"
out = root / "reports"
out.mkdir(exist_ok=True)
w = pd.read_csv(data / "trade_windows.csv")
g = pd.read_csv(data / "games.csv")
d = pd.read_csv(data / "deals.csv")
assert not w.duplicated(["date", "team"]).any()
assert w.season.nunique() == 15
logs = {}
for season, games in g.groupby("season"):
    for team in games.home.unique():
        home = games[games.home == team]
        away = games[games.away == team]
        logs[season, team] = pd.concat(
            [
                home.set_index("date").eval("home_pts-away_pts"),
                away.set_index("date").eval("away_pts-home_pts"),
            ]
        ).sort_index()


def stats(log, date, n):
    a, b = log[log.index < date].tail(n), log[log.index > date].head(n)
    if min(len(a), len(b)) < n:
        return None
    return a.mean(), b.mean(), (a > 0).sum(), (b > 0).sum(), a.index[0], b.index[-1]


trade_dates = (
    d.assign(team=d.teams.str.split("|")).explode("team").groupby("team").date.agg(list)
)
comparisons = []
for row in w.itertuples():
    for n in [5, 10, 20]:
        s = stats(logs[row.season, row.team], row.date, n)
        if s is None:
            continue
        pre, post, w1, w2, start, end = s
        if n == 10:
            assert (pre, post, w1, w2) == (
                row.pre_margin,
                row.post_margin,
                row.pre_wins,
                row.post_wins,
            )
            assert round(post - pre, 1) == row.margin_change
        comparisons.append(
            dict(
                season=row.season,
                date=row.date,
                team=row.team,
                games=n,
                before=pre,
                after=post,
                margin=round(post - pre, 2),
                wins=w2 - w1,
                nearby=any(
                    start <= t <= end and t != row.date for t in trade_dates[row.team]
                ),
            )
        )
a = pd.DataFrame(comparisons)
assert a.games.eq(10).sum() == len(w)
a.to_csv(out / "windows.csv", index=False)


def summarize(frame):
    return dict(
        n=len(frame),
        before=frame.before.mean(),
        after=frame.after.mean(),
        mean=frame.margin.mean(),
        median=frame.margin.median(),
        q25=frame.margin.quantile(0.25),
        q75=frame.margin.quantile(0.75),
        improved=(frame.margin > 0).mean(),
        unchanged=(frame.margin == 0).mean(),
        wins_change=frame.wins.mean(),
        more_wins=(frame.wins > 0).mean(),
    )


rows = []
for n, b in a.groupby("games"):
    for scope, c in [("all", b), ("isolated", b[~b.nearby])]:
        for key in ["season", "team"]:
            for val, frame in c.groupby(key):
                rows.append(
                    dict(games=n, scope=scope, group=key, label=val, **summarize(frame))
                )
        rows.append(
            dict(games=n, scope=scope, group="overall", label="All", **summarize(c))
        )
summary = pd.DataFrame(rows)
summary.to_csv(out / "summary.csv", index=False, float_format="%.6f")
print(summary[summary.group == "overall"].round(3).to_string(index=False))

# Static companion for project users
fig, (ax, bx) = plt.subplots(
    1, 2, figsize=(12, 6.4), gridspec_kw={"width_ratios": [1.2, 1]}
)
fig.subplots_adjust(left=0.1, right=0.96, top=0.78, bottom=0.18, wspace=0.32)
fig.text(0.04, 0.92, "NBA trades  /  2010–11 to 2024–25", fontsize=20, weight="bold")
fig.text(
    0.04,
    0.86,
    "Change in scoring margin per game   •   10 games before and after   •   506 team dates",
    fontsize=12,
)
s = summary.query("games==10 and scope=='all' and group=='season'")
colors = ["#087664" if v > 0 else "#b64137" for v in s["mean"]]
ax.barh(range(len(s)), s["mean"], color=colors, height=0.62)
ax.set_yticks(range(15), [f"{y-1}–{y%100:02}" for y in s.label], fontsize=9)
ax.invert_yaxis()
ax.axvline(0, color="#506070", lw=0.8)
ax.set_xlim(-1.5, 2.1)
for j, v in enumerate(s["mean"]):
    ax.text(
        v + np.sign(v) * 0.06,
        j,
        f"{v:+.2f}",
        ha="left" if v > 0 else "right",
        va="center",
        fontsize=9,
    )
ax.set_title("Average change by season", loc="left", pad=16)
bx.hist(w.margin_change, bins=np.arange(-22, 21, 2), color="#3b6e99", rwidth=0.93)
bx.axvline(0, color="#263644", lw=1.3)
bx.set_title("Team dates by margin change", loc="left", pad=16)
bx.set_ylabel("Team dates")
for axis in (ax, bx):
    axis.spines[:].set_visible(False)
    axis.tick_params(length=0, pad=5)
    axis.set_xlabel("Change in points per game", labelpad=10)
fig.text(
    0.04,
    0.04,
    "Each team counts once per date. Same-day games excluded. Before-and-after differences do not establish causation.",
    fontsize=10,
)
fig.savefig(out / "trade-impact.png", dpi=160)
