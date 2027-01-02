from archetypes import SAVE, NAMES
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ink = "#142e43"
muted = "#435e72"
gain = "#006d60"
loss = "#af472b"
grid = "#e4eaee"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": ink,
        "axes.labelcolor": muted,
        "xtick.color": muted,
        "ytick.color": ink,
        "font.size": 11,
    }
)


def page(title, sub):
    f = plt.figure(figsize=(12.6, 7.6))
    f.text(0.035, 0.925, title, size=21, weight="bold")
    f.text(0.035, 0.87, sub, color=muted, size=12)
    return f


def strip(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=grid)
    ax.axvline(0, lw=1, color=muted)


def heat(ax, frame, columns, labels, limit):
    v = frame.to_numpy()
    cmap = LinearSegmentedColormap.from_list(
        "margin", ["#a03b25", "#f5f5f2", "#006655"]
    )
    ax.imshow(v, cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.set_xticks(range(len(columns)), columns)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(labels)), labels)
    for (i, j), n in np.ndenumerate(v):
        ax.text(
            j,
            i,
            "—" if np.isnan(n) else f"{n:+.1f}",
            ha="center",
            va="center",
            color="white" if abs(n) > 0.58 * limit else ink,
            size=11,
            weight="medium",
        )


def main():
    t = pd.read_csv(SAVE / "windows.csv")
    s = (
        pd.read_csv(SAVE / "summary.csv")
        .query('scope=="All" and metric=="overall"')
        .set_index("group")
        .loc[NAMES]
    )
    f = page(
        "Rotation additions beat expectations in 8 of 10 seasons",
        "345 team dates    /    Average scoring margin above the no-trade forecast, in points per game",
    )
    f.text(0.194, 0.788, "Games after trade", weight="bold", size=13)
    f.text(0.507, 0.788, "20-game mean and 95% interval", weight="bold", size=13)
    f.text(0.875, 0.788, "Seasons > 0", weight="bold", size=11)
    a = f.add_axes([0.194, 0.495, 0.25, 0.215])
    heat(
        a,
        t.groupby("type")[["early", "middle", "late"]].mean().loc[NAMES],
        ["1–5", "6–10", "11–20"],
        [f'{k} ({s.loc[k,"n"]})' for k in NAMES],
        2,
    )
    b = f.add_axes([0.507, 0.495, 0.30, 0.215])
    strip(b)
    b.set_ylim(3.5, -0.5)
    b.set_xlim(-4, 4)
    b.set_yticks([])
    for j, r in enumerate(s.itertuples()):
        color = gain if r.mean > 0 else loss
        b.plot([r.low, r.high], [j, j], color=color, lw=2)
        b.scatter(r.mean, j, color=color, s=52, zorder=3)
        b.text(
            1.03,
            j,
            f"{r.mean:+.2f}",
            transform=b.get_yaxis_transform(),
            va="center",
            weight="bold",
        )
        b.text(
            1.33,
            j,
            f"{r.positive_seasons} / {r.seasons}",
            transform=b.get_yaxis_transform(),
            va="center",
            ha="center",
        )
    f.text(0.194, 0.388, "20-game mean by season", size=13, weight="bold")
    h = f.add_axes([0.194, 0.122, 0.766, 0.194])
    seasons = t.pivot_table(index="type", columns="season", values="overall").loc[NAMES]
    heat(h, seasons, [f"{y-1}–{y%100:02}" for y in seasons.columns], NAMES, 4)
    f.text(
        0.035,
        0.048,
        "Green indicates above forecast. Dashes mark missing seasons. Intervals resample whole seasons. Counts in parentheses are team dates.",
        color=muted,
        size=10.5,
    )
    f.savefig(SAVE / "archetypes.png", dpi=165)
    plt.close(f)

    f = page(
        "How did teams and newcomers adjust?",
        "Same teams and players in both periods    /    Open circle = first five games    /    Filled circle = next five",
    )
    pairs = pd.read_csv(SAVE / "shared_pairs.csv")
    people = pd.read_csv(SAVE / "arrivals.csv").query("paired")
    for left, data, keys, title, unit, lim in [
        (
            0.19,
            pairs,
            ["first5", "next5"],
            "Team results in shared games",
            "Margin above forecast (pts/game)",
            (-1, 2.7),
        ),
        (
            0.678,
            people,
            ["first5_gs36", "next5_gs36"],
            "Newcomer performance",
            "Game Score per 36 minutes",
            (10, 14.5),
        ),
    ]:
        ax = f.add_axes([left, 0.35, 0.245, 0.385])
        strip(ax)
        ax.set_title(title, loc="left", size=13, pad=18, weight="bold")
        ax.set_xlim(*lim)
        ax.set_xlabel(unit, labelpad=10)
        ax.set_ylim(4.5, -0.5)
        labels = []
        for i, k in enumerate(["All types"] + NAMES):
            group = data if not i else data[data.type == k]
            x, y = group[keys].mean()
            labels.append(f"{k} ({len(group)})")
            color = gain if y > x else loss
            ax.plot([x, y], [i, i], lw=3, color=color)
            ax.scatter(x, i, s=74, edgecolor=ink, facecolor="white", zorder=3)
            ax.scatter(y, i, s=44, color=color, zorder=4)
            ax.text(
                1.04,
                i,
                f"{y-x:+.2f}",
                va="center",
                transform=ax.get_yaxis_transform(),
                color=color,
                weight="bold",
            )
        ax.set_yticks(range(5), labels)
        ax.axhline(0.5, color=grid)
    f.text(0.035, 0.204, "Shared games", weight="bold")
    f.text(
        0.18,
        0.204,
        "At least one arrival and three returning regulars logged 10+ minutes each. They may have played separate shifts.",
        size=10.5,
    )
    f.text(0.035, 0.151, "Newcomers", weight="bold")
    f.text(
        0.18,
        0.151,
        "First ten appearances within 20 team games, with 50+ minutes per block and 100+ minutes before the trade.",
        size=10.5,
    )
    f.text(
        0.035,
        0.066,
        "Labels at right show the change between blocks. Samples favor available players and stable rotations. Neither measure directly captures chemistry.",
        size=10.5,
        color=muted,
    )
    f.savefig(SAVE / "adjustment.png", dpi=165)
    plt.close(f)


if __name__ == "__main__":
    main()
