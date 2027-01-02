"""Compare the ability to forecast unseen outcomes and the full 20-game verdict."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from dynamic import D


def plot():
    s = pd.read_csv(D / "scores.csv").query('scope=="All"')
    ink = "#142f44"
    gray = "#4c6274"
    teal = "#007566"
    blue = "#415b9c"
    orange = "#a64720"
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(12.5, 6.2), gridspec_kw={"width_ratios": [1.16, 1]}
    )
    fig.subplots_adjust(left=0.075, right=0.965, top=0.715, bottom=0.25, wspace=0.23)
    fig.text(
        0.035,
        0.915,
        "When can we forecast NBA trade outcomes?",
        fontsize=21,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.035,
        0.846,
        "345 team dates   /   Ten held-out seasons   /   Success means scoring margin above the no-trade forecast",
        fontsize=12,
        color=gray,
    )
    for ax in [a, b]:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=gray)
        ax.grid(axis="y", color="#e2e7ed")
        ax.axhline(0.5, ls=":", color=gray, lw=1.1)
        ax.axhline(0.6, ls="--", color=gray, lw=1)
        ax.set_xlabel("Games observed", labelpad=8, color=gray)
        ax.set_axisbelow(True)
    a.set_title(
        "Forecasting games 11–20",
        loc="left",
        fontsize=14,
        weight="bold",
        color=ink,
        pad=14,
    )
    a.set_ylabel("ROC AUC", color=gray, labelpad=10)
    a.set_xticks(range(11))
    a.set_xlim(-0.2, 10.25)
    a.set_ylim(0.34, 0.799)
    a.set_yticks([0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75])
    for model, name, color in [
        ("raw", "Average margin", teal),
        ("dynamic", "Full lineup model", blue),
    ]:
        z = s[(s.target == "future10") & (s.model == model)]
        if model == "raw":
            a.fill_between(
                z.k.values,
                z.joint_lower.values,
                z.joint_upper.values,
                color=teal,
                alpha=0.10,
                lw=0,
            )
        a.plot(z.k, z.auc, "o-", label=name, color=color, lw=2.3, ms=4)
    a.annotate(
        "Game 6  ·  0.618",
        xy=(6, 0.618),
        xytext=(2.0, 0.74),
        fontsize=11,
        weight="bold",
        color=teal,
        arrowprops={"arrowstyle": "->", "color": teal},
    )
    a.legend(frameon=False, loc="lower left", ncol=2, fontsize=9.5)
    b.set_title(
        "What counts toward success?",
        loc="left",
        fontsize=14,
        weight="bold",
        color=ink,
        pad=14,
    )
    b.set_xlim(-0.3, 19.4)
    b.set_ylim(0.39, 1.02)
    b.set_xticks([0, 3, 5, 8, 10, 12, 15, 19])
    for target, label, color in [
        ("verdict", "Full 20 games", orange),
        ("remaining", "Unplayed games only", teal),
    ]:
        z = s[(s.target == target) & (s.model == "raw")]
        b.plot(z.k, z.auc, "o-", color=color, lw=2.2, ms=3.4, label=label)
    b.legend(frameon=False, loc="lower left", ncol=2, fontsize=9.5)
    fig.text(
        0.035,
        0.102,
        "Left shading shows the 95% band across models and checkpoints. The dashed line marks 0.60 AUC and the dotted line marks chance.",
        fontsize=10.3,
        color=gray,
    )
    fig.text(
        0.035,
        0.05,
        "Right: both curves use average scoring margin. The full 20-game result includes games already played.",
        fontsize=10.3,
        color=gray,
    )
    fig.savefig(D / "forecast_curve.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot()
