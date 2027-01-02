"""Exact probability-scale interventional SHAP for held-out trade predictions."""
from math import comb
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import sys
from pathlib import Path

# Make sibling experiments available when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "03_improvement"))

from advanced import COMPACT as F, KEY, DATA, OUT

LABEL = dict(
    zip(
        F,
        [
            "Recent margin",
            "Recent wins",
            "Season margin",
            "Opponent strength",
            "Home share",
            "Net Game Score",
            "Roster fit",
        ],
    )
)
CASES = [
    ("2018-11-12", "Butler", "PHI", "MIN", 202710),
    ("2021-01-16", "Harden", "BKN", "HOU", 201935),
    ("2022-02-10", "Harden", "PHI", "BKN", 201935),
    ("2023-02-06", "Irving", "DAL", "BKN", 202681),
    ("2023-02-09", "Durant", "PHX", "BKN", 201142),
    ("2025-02-02", "Dončić / Davis", "LAL", "DAL", 1629029),
    ("2025-02-06", "Butler", "GSW", "MIA", 202710),
]


def explain(background, observed, intercept):
    # Inputs are per-column linear terms, before the logistic link.
    n = observed.shape[1]
    masks = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
    fixed = observed @ masks.T
    remainder = background @ (1 - masks).T + intercept
    # One shared training row supplies all absent columns in each hybrid.
    v = np.stack([expit(remainder + row).mean(axis=0) for row in fixed])
    phi = np.empty_like(observed)
    for j in range(n):
        before = np.flatnonzero(masks[:, j] == 0)
        weights = np.array(
            [1 / (n * comb(n - 1, int(k))) for k in masks[before].sum(1)]
        )
        phi[:, j] = (v[:, before + (1 << j)] - v[:, before]) @ weights
    np.testing.assert_allclose(v[:, 0] + phi.sum(axis=1), v[:, -1], atol=1e-12, rtol=0)
    return v[:, 0], phi


def compute():
    data = pd.read_csv(OUT / "advanced_features.csv").merge(
        pd.read_csv(DATA / "trade_windows.csv")[
            KEY
            + [
                "pre_margin",
                "pre_wins",
                "post_margin",
                "post_wins",
                "margin_change",
                "deal_ids",
                "incoming",
                "outgoing",
            ]
        ],
        on=KEY + ["pre_margin", "pre_wins"],
        validate="1:1",
    )
    pred = pd.read_csv(OUT / "advanced_predictions.csv")[KEY + ["Compact", "nearby"]]
    assert len(data) == 506
    pieces = []
    for y in sorted(pred.season.unique()):
        train = data[data.season < y]
        test = data[data.season == y].merge(pred, on=KEY, validate="1:1")
        scale = StandardScaler().fit(train[F])
        a, b = scale.transform(train[F]), scale.transform(test[F])
        model = LogisticRegression(
            C=0.25, solver="liblinear", intercept_scaling=10, random_state=4240
        ).fit(a, train.margin_change.gt(0))
        base, phi = explain(a * model.coef_[0], b * model.coef_[0], model.intercept_[0])
        np.testing.assert_allclose(
            base, model.predict_proba(a)[:, 1].mean(), atol=1e-10
        )
        np.testing.assert_allclose(base + phi.sum(1), test.Compact, atol=1e-9, rtol=0)
        test["base_probability"] = base
        test[["pp_" + f for f in F]] = 100 * phi
        pieces.append(test)
    df = pd.concat(pieces, ignore_index=True)
    assert len(df) == len(pred) == 354
    df["team_context_pp"] = df[["pp_" + f for f in F[:5]]].sum(axis=1)
    df["trade_pp"] = df.pp_net_game_score + df.pp_fit_total
    df.to_csv(OUT / "shap_values.csv", index=False)
    rows = []
    for f in F:
        v = df["pp_" + f]
        annual = v.abs().groupby(df.season).mean()
        rows.append(
            dict(
                feature=f,
                mean_abs_pp=v.abs().mean(),
                median_abs_pp=v.abs().median(),
                min_season_mean=annual.min(),
                max_season_mean=annual.max(),
                corr=df[f].corr(v),
                isolated_abs_pp=v[~df.nearby].abs().mean(),
            )
        )
    rank = pd.DataFrame(rows).sort_values("mean_abs_pp", ascending=False)
    rank["share"] = rank.mean_abs_pp / rank.mean_abs_pp.sum()
    rank.to_csv(OUT / "shap_importance.csv", index=False)
    print(rank.round(3).to_string(index=False))
    return df, rank


def trades(df):
    games = pd.read_csv(DATA / "games.csv").sort_values("date")
    p = pd.read_csv(DATA / "player_games.csv")
    rows = []
    for date, name, dest, source, pid in CASES:
        for team in [dest, source]:
            r = df[(df.date == date) & (df.team == team)].iloc[0].to_dict()
            r["case"] = name
            log = games[
                (games.season == r["season"])
                & (games.date > date)
                & ((games.away == team) | (games.home == team))
            ].head(10)
            assert len(log) == 10
            if team == dest or name == "Dončić / Davis":
                player = pid if team == dest else 203076
                played = p[
                    (p.personId == player)
                    & (p.team == team)
                    & p.gameId.isin(log.gameId)
                ]
                r["star_in"] = (
                    name if "/" not in name else ("Dončić" if team == dest else "Davis")
                )
                r["appearances"] = len(played)
            rows.append(r)
    c = pd.DataFrame(rows)
    c.to_csv(OUT / "blockbusters.csv", index=False)
    print(
        c[
            [
                "date",
                "case",
                "team",
                "Compact",
                "pre_margin",
                "post_margin",
                "margin_change",
                "team_context_pp",
                "trade_pp",
                "nearby",
                "appearances",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    return c


def charts(df, rank, c):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    ink = "#152f45"
    gray = "#52677a"
    teal = "#087369"
    rust = "#ac402a"
    line = "#e1e7eb"
    cmap = LinearSegmentedColormap.from_list("value", ["#2354ac", "#a39ab7", "#c3315d"])
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": ink,
            "axes.labelcolor": gray,
            "xtick.color": gray,
            "ytick.color": ink,
            "font.size": 11,
        }
    )

    def page(title, sub, height):
        fig = plt.figure(figsize=(12, height))
        fig.text(0.035, 0.928, title, size=21, weight="bold")
        fig.text(0.035, 0.875, sub, size=11, color=gray)
        return fig

    def save(fig, name):
        fig.savefig(OUT / (name + ".png"), dpi=170)
        plt.close(fig)

    fig = page(
        "What moves the probability of improvement?",
        "354 held-out team dates   /   2015–16 to 2024–25   /   Changes in predicted probability, in percentage points",
        6.8,
    )
    ax = fig.add_axes([0.19, 0.185, 0.49, 0.59])
    bx = fig.add_axes([0.745, 0.185, 0.19, 0.59])
    for axis in (ax, bx):
        axis.spines[:].set_visible(False)
        axis.set_ylim(6.6, -0.6)
        axis.tick_params(length=0, pad=7)
    ax.set_yticks(range(7), [LABEL[f] for f in rank.feature])
    bx.set_yticks([])
    bx.set_xticks([])
    bx.set_xlim(0, 25)
    ax.axvline(0, lw=1, color=gray)
    ax.grid(axis="x", color=line)
    ax.set_axisbelow(True)
    ax.set_xlabel("SHAP contribution (percentage points)", labelpad=10)
    ax.set_title("Individual predictions", loc="left", size=12, weight="bold", pad=12)
    bx.set_title("Mean absolute SHAP", loc="left", size=12, weight="bold", pad=12)
    rng = np.random.default_rng(4240)
    for i, row in enumerate(rank.itertuples()):
        f = row.feature
        x = df["pp_" + f].to_numpy()
        offsets = np.zeros(len(x))
        bins = np.rint(x / 1.3)
        for b in np.unique(bins):
            ids = rng.permutation(np.flatnonzero(bins == b))
            offsets[ids] = (np.arange(len(ids)) - (len(ids) - 1) / 2) * min(
                0.058, 0.70 / len(ids)
            )
        ax.scatter(
            x,
            i + offsets,
            c=df[f].rank(pct=True),
            vmin=0,
            vmax=1,
            cmap=cmap,
            s=11,
            alpha=0.78,
            lw=0,
        )
        bx.barh(i, row.mean_abs_pp, height=0.46, color="#285778")
        bx.text(
            row.mean_abs_pp + 0.55,
            i,
            f"{row.mean_abs_pp:.2f}",
            va="center",
            weight="bold",
            size=10,
        )
    cb = fig.add_axes([0.19, 0.044, 0.13, 0.013])
    cb.imshow(np.linspace(0, 1, 256)[None, :], cmap=cmap, aspect="auto")
    cb.set_axis_off()
    fig.text(0.18, 0.044, "Low", ha="right", size=10)
    fig.text(0.33, 0.044, "High feature value", size=10)
    fig.text(
        0.935,
        0.044,
        "Reference for each season: earlier team dates only",
        ha="right",
        size=10,
        color=gray,
    )
    save(fig, "shap_summary")

    fig = page(
        "Seven trades, fourteen team outcomes",
        "Predicted chance of a higher scoring margin vs. actual change in points per game over the next ten games",
        8.6,
    )
    ax = fig.add_axes([0.03, 0.115, 0.94, 0.68])
    ax.set_xlim(0, 1)
    ax.set_ylim(13.65, -0.65)
    ax.axis("off")
    for x, t in [
        (0.006, "Trade"),
        (0.19, "Team"),
        (0.26, "Recent"),
        (0.338, "Season"),
        (0.414, "Opp."),
        (0.487, "Wins"),
        (0.56, "Home"),
        (0.63, "Score"),
        (0.70, "Fit"),
        (0.802, "Chance"),
        (0.907, "Change"),
        (0.98, "GP"),
    ]:
        ax.text(
            x, -1.03, t, weight="bold", ha="left" if x < 0.19 else "center", fontsize=10
        )
    ax.text(
        0.48,
        -1.75,
        "SHAP contributions in percentage points",
        ha="center",
        color=gray,
        size=10,
    )
    from matplotlib.patches import Rectangle

    for i, r in c.iterrows():
        if i % 2 == 0:
            ax.axhline(i - 0.5, color=line, lw=1)
            ax.text(0.006, i + 0.32, r["case"], size=11, weight="bold", va="center")
            ax.text(0.006, i + 0.86, r.date, color=gray, size=9, va="center")
        ax.text(
            0.19,
            i,
            r.team + ("*" if r.nearby else ""),
            ha="center",
            va="center",
            weight="bold",
        )
        for x, k in zip(
            [0.26, 0.338, 0.414, 0.487, 0.56, 0.63, 0.70],
            [
                "pre_margin",
                "season_margin",
                "recent_opp_margin",
                "pre_wins",
                "recent_home_share",
                "net_game_score",
                "fit_total",
            ],
        ):
            v = r["pp_" + k]
            ax.add_patch(
                Rectangle(
                    (x - 0.033, i - 0.42),
                    0.066,
                    0.84,
                    color=teal if v > 0 else rust,
                    alpha=min(0.82, abs(v) / 30),
                    lw=0,
                )
            )
            ax.text(
                x,
                i,
                f"{v:+.1f}" if abs(v) >= 0.05 else "0.0",
                ha="center",
                va="center",
                size=10,
                color="white" if abs(v) > 18 else ink,
            )
        ax.text(0.802, i, f"{r.Compact:.1%}", ha="center", va="center", weight="bold")
        ax.text(
            0.907,
            i,
            f"{r.margin_change:+.1f}",
            ha="center",
            va="center",
            weight="bold",
            color=teal if r.margin_change > 0 else rust,
        )
        ax.text(
            0.98,
            i,
            str(int(r.appearances)) if pd.notna(r.appearances) else "–",
            ha="center",
            va="center",
        )
    fig.text(
        0.035,
        0.069,
        "Recent and Season are scoring margins. Opp. is opponent strength. Score is net Game Score. GP counts games the incoming star played.",
        size=10,
        color=gray,
    )
    fig.text(
        0.035,
        0.036,
        "* Another trade date in the window. Rows combine all same-day deals. Only the two featured teams are shown for multi-team deals.",
        size=10,
        color=gray,
    )
    save(fig, "blockbuster_shap")

    fig = page(
        "Why the model underestimated Golden State",
        "Jimmy Butler trade   /   February 6, 2025   /   Observed scoring margin rose from −2.8 to +13.9 points per game",
        6.8,
    )
    ax = fig.add_axes([0.20, 0.16, 0.73, 0.62])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    r = c[c.team == "GSW"].iloc[0]
    keys = sorted(F, key=lambda k: abs(r["pp_" + k]), reverse=True)
    ax.set_yticks(range(9), ["Reference"] + [LABEL[k] for k in keys] + ["Prediction"])
    ax.set_ylim(8.6, -0.6)
    ax.set_xlim(0, 84)
    ax.set_xlabel("Probability of improving scoring margin (%)", labelpad=12)
    start = 100 * r.base_probability
    for i, k in enumerate([None] + keys + [None]):
        if k is None:
            ax.barh(i, start, height=0.56, color=ink)
            ax.text(start + 1, i, f"{start:.1f}%", weight="bold", va="center")
        else:
            v = r["pp_" + k]
            ax.barh(i, v, left=start, height=0.56, color=teal if v > 0 else rust)
            ax.text(
                max(start, start + v) + 1,
                i,
                f"{v:+.2f} pp",
                va="center",
                color=teal if v > 0 else rust,
            )
            start += v
        if i < 8:
            ax.plot([start, start], [i + 0.28, i + 0.72], color=gray, lw=0.9, ls=":")
    np.testing.assert_allclose(start, 100 * r.Compact)
    fig.text(
        0.035,
        0.034,
        "The reference is the model’s mean prediction on earlier seasons. Each step adds one feature’s SHAP contribution.",
        color=gray,
        size=10,
    )
    save(fig, "butler_waterfall")


if __name__ == "__main__":
    values, ranking = compute()
    cases = trades(values)
    charts(values, ranking, cases)
