"""Update a post-trade outlook using completed team scoring margins."""
import argparse
import pandas as pd
from dynamic import D, predict_margin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "margins",
        nargs="*",
        type=int,
        help="Team points minus opponent points, after trade date",
    )
    args = parser.parse_args()
    k = len(args.margins)
    if k > 19 or 0 in args.margins:
        parser.error(
            "Supply at most 19 completed games, each with a nonzero final margin."
        )
    scores = (
        pd.read_csv(D / "scores.csv")
        .query("scope=='All' and model=='raw' and k==@k")
        .set_index("target")
    )
    print(f"{k} games observed. Success means beating the no-trade forecast.")
    for target, label in [
        ("future10", "Games 11–20"),
        ("remaining", f"Games {k+1}–20"),
        ("verdict", "Full 20 games (includes observed results)"),
    ]:
        if target not in scores.index:
            continue
        p = predict_margin(args.margins, target)
        s = scores.loc[target]
        flag = "passes" if s.joint_pass else "below"
        print(
            f"{label}: {p:.1%} probability | historical AUC {s.auc:.3f} | {flag} screening threshold"
        )


if __name__ == "__main__":
    main()
