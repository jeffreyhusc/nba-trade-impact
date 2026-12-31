"""Build a two-panel summary of excess.py results."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from excess import DEST


def draw():
    ink = "#172e42"
    blue = "#25587b"
    teal = "#087368"
    gray = "#536779"
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.8))
    fig.subplots_adjust(left=0.182, right=0.96, top=0.71, bottom=0.26, wspace=0.82)
    fig.text(
        0.035,
        0.91,
        "How much did teams improve beyond expectations?",
        fontsize=21,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.035,
        0.835,
        "2015–16 to 2024–25   /   Ten games on each side of the trade   /   354 team dates",
        fontsize=12,
        color=gray,
    )
    for axis in [ax, bx]:
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, pad=8, colors=ink)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#e1e7eb")
        axis.axvline(0, color=gray, lw=1.2, ls="--")
    ax.set_title(
        "Mean change in scoring margin", loc="left", color=ink, pad=18, weight="bold"
    )
    bx.set_title(
        "Change in prediction accuracy", loc="left", color=ink, pad=18, weight="bold"
    )
    est = pd.read_csv(DEST / "estimates.csv").set_index(["scope", "measure"])
    metrics = pd.read_csv(DEST / "metrics.csv").query('scope=="All"').set_index("model")

    def dot(axis, i, avg, low, high, color):
        axis.plot([low, high], [i, i], color=color, lw=2)
        axis.scatter(avg, i, s=52, color=color, zorder=3)
        axis.text(
            1.03,
            i,
            f"{avg:+.2f}",
            transform=axis.get_yaxis_transform(),
            va="center",
            color=color,
            weight="bold",
        )

    labels = []
    for i, (scope, name, title) in enumerate(
        [
            ("All", "observed_change", "Observed"),
            ("All", "expected_change", "Expected without trade"),
            ("All", "excess", "Above expectation"),
            ("Isolated", "excess", "No nearby trades"),
            ("All", "difference_in_changes", "Matched comparison"),
        ]
    ):
        r = est.loc[scope, name]
        labels.append(f"{title} ({int(r.n)})")
        dot(ax, i, r["mean"], r.low, r.high, teal if i == 2 else blue)
    ax.set_yticks(range(5), labels)
    ax.set_ylim(4.5, -0.5)
    ax.set_xlabel("Points per game", labelpad=10)
    for j, k in enumerate(
        ["historical_mean", "context", "original", "new_only", "combined"]
    ):
        r = metrics.loc[k]
        dot(bx, j, r.mae_gain_vs_zero, r.low, r.high, teal if j == 4 else blue)
    bx.set_yticks(
        range(5),
        [
            "Historical mean",
            "Team context",
            "Context + original features",
            "New features",
            "Combined model",
        ],
    )
    bx.set_ylim(4.5, -0.5)
    bx.set_xlabel("Reduction in mean absolute error (points/game)", labelpad=10)
    fig.text(
        0.035,
        0.097,
        "Left: the matched comparison uses same-date teams with similar prior results. Right: each model is compared with predicting zero excess.",
        fontsize=10.5,
        color=gray,
    )
    fig.text(
        0.035,
        0.045,
        "Bars show 95% intervals from resampling ten test seasons. They do not capture bias from unmeasured differences between teams.",
        fontsize=10.5,
        color=gray,
    )
    fig.savefig(DEST / "excess.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    draw()
