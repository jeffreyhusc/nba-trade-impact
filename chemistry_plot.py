"""Error comparisons for the same 345 team dates at every horizon."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from lineups import DEST

m = (
    pd.read_csv(DEST / "metrics.csv")
    .query('scope=="All"')
    .set_index(["phase", "model"])
)
ink = "#142e43"
gray = "#516575"
fig, ax = plt.subplots(figsize=(11, 5.2))
fig.subplots_adjust(left=0.18, right=0.65, bottom=0.26, top=0.70)
fig.text(
    0.043,
    0.89,
    "Did lineup history improve trade forecasts?",
    color=ink,
    weight="bold",
    size=21,
)
fig.text(
    0.043,
    0.80,
    "345 team dates   /   2015–16 through 2024–25   /   Positive values favor the chemistry model",
    color=gray,
    size=11,
)
ax.axvline(0, color=gray, ls="--", lw=1)
ax.spines[:].set_visible(False)
ax.set_axisbelow(True)
ax.grid(axis="x", color="#e5eaee")
ax.set_xlim(-0.15, 0.1)
ax.set_ylim(3.5, -0.5)
ax.set_yticks(range(4), ["Games 1–5", "Games 6–10", "Games 11–20", "All 20 games"])
ax.tick_params(length=0, pad=8, labelsize=11)
for x, t in [(1.10, "V2 error"), (1.30, "V3 error"), (1.54, "V3 wins¹")]:
    ax.text(x, 1.03, t, transform=ax.transAxes, ha="center", color=ink, weight="bold")
for j, key in enumerate(["early", "middle", "late", "overall"]):
    a, b = m.loc[key, "V2"], m.loc[key, "V3"]
    color = "#ab422c" if b.high < 0 else "#376386"
    ax.plot([b.low, b.high], [j, j], color=color, lw=2)
    ax.scatter(b.gain, j, color=color, s=58, zorder=4)
    for x, value in [
        (1.1, f"{a.mae:.3f}"),
        (1.30, f"{b.mae:.3f}"),
        (1.54, f"{int(b.better_seasons)} / 10"),
    ]:
        ax.text(
            x,
            j,
            value,
            transform=ax.get_yaxis_transform(),
            ha="center",
            va="center",
            color=ink,
            size=11,
        )
ax.set_xlabel("Reduction in mean absolute error (points per game)", labelpad=10)
fig.text(
    0.043,
    0.044,
    "Lines show paired 95% season-bootstrap intervals.    ¹ Test seasons in which V3 had lower error than V2.",
    size=10,
    color=gray,
)
fig.savefig(DEST / "comparison.png", dpi=165)
