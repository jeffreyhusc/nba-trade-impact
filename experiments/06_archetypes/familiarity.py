"""Retrospective co-appearance check, separate from clustering."""
import pandas as pd
import numpy as np
from archetypes import DATA, DEST, KEY, SAVE, PHASES, describe


def run():
    t = pd.read_csv(SAVE / "windows.csv")
    moves = pd.read_csv(DEST / "players.csv")
    groups = dict(tuple(moves.groupby(KEY)))
    p = pd.read_csv(DATA / "player_games.csv")
    rotations = dict(tuple(p.groupby(["season", "team"])))
    g = pd.read_csv(DATA / "games.csv")
    games = pd.concat(
        [
            g.assign(team=g[k], margin=g[k + "_pts"] - g[o + "_pts"])
            for k, o in [("home", "away"), ("away", "home")]
        ]
    ).sort_values("date")
    teams = dict(tuple(games.groupby(["season", "team"])))
    cases = []
    for r in t.itertuples():
        key = r.season, r.date, r.team
        m = groups[key]
        incoming = m[m.sign == 1].personId
        outgoing = m[m.sign == -1].personId
        log = teams[r.season, r.team]
        box = rotations[r.season, r.team]
        before = log[log.date < r.date].tail(10)
        after = log[log.date > r.date].head(20)
        retained = box[box.gameId.isin(before.gameId) & ~box.personId.isin(outgoing)]
        core = retained.groupby("personId").numMinutes.sum().nlargest(5).index
        appeared = box[box.gameId.isin(after.gameId) & (box.numMinutes >= 10)]
        shared = 0
        for i, game in enumerate(after.itertuples()):
            active = appeared[appeared.gameId == game.gameId].personId
            phase = next(
                k for k, (a, b) in PHASES.items() if a <= i < b and k != "overall"
            )
            together = active.isin(incoming).any() and active.isin(core).sum() >= 3
            cases.append(
                dict(
                    zip(KEY, key),
                    type=r.type,
                    clean=r.clean20,
                    game=i + 1,
                    gameId=game.gameId,
                    shared=together,
                    prior_shared=shared,
                    excess=game.margin - getattr(r, phase + "_expected"),
                )
            )
            shared += int(together)
    games = pd.DataFrame(cases)
    games.to_csv(SAVE / "shared_games.csv", index=False)
    shared = games[games.shared & (games.prior_shared < 10)].copy()
    shared["stage"] = np.where(shared.prior_shared < 5, "first5", "next5")
    idx = KEY + ["type", "clean"]
    valid = shared.groupby(idx).filter(lambda f: len(f) == 10)
    paired = valid.pivot_table(
        index=idx, columns="stage", values="excess"
    ).reset_index()
    paired["shift"] = paired.next5 - paired.first5
    paired = paired.merge(t[KEY + ["early", "middle", "late"]], on=KEY, validate="1:1")
    paired["calendar_shift"] = paired.middle - paired.early
    paired["shared_minus_calendar"] = paired["shift"] - paired.calendar_shift
    paired.to_csv(SAVE / "shared_pairs.csv", index=False)
    rows = []
    for name, f in [("All", paired), ("Isolated", paired[paired.clean])]:
        for by in ["all", "type"]:
            rows += describe(
                f.assign(all="All types"),
                by,
                ["first5", "next5", "shift", "calendar_shift", "shared_minus_calendar"],
                name,
            )
    results = pd.DataFrame(rows)
    results.to_csv(SAVE / "shared_summary.csv", index=False)
    print(results.query('metric=="shift"').round(2).to_string(index=False))
    print(paired.groupby("type")[["first5", "next5"]].mean())
    print(paired[["first5", "next5"]].mean())
    print(pd.read_csv(SAVE / "control_check.csv")[list(PHASES)].mean())


if __name__ == "__main__":
    run()
