"""Reconstruct team stints from NBA Stats play-by-play and check against box minutes."""
import re, unicodedata
from collections import defaultdict
import hashlib, json, subprocess, tarfile

import pandas as pd

import sys
from pathlib import Path

# Make sibling experiments available when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "03_improvement"))

from advanced import DATA, OUT

CACHE = DATA.parent / "raw/pbp"
DEST = OUT / "v3"
DEST.mkdir(exist_ok=True)
SOURCE = "https://raw.githubusercontent.com/shufinskiy/nba_data/main/datasets/"


def fetch(name):
    CACHE.mkdir(parents=True, exist_ok=True)
    file = CACHE / name
    if not file.exists():
        tmp = file.with_suffix(".partial")
        subprocess.run(
            ["curl", "-fsSL", "--retry", "2", SOURCE + file.name, "-o", str(tmp)],
            check=True,
        )
        tmp.replace(file)
    return file


def supplement(missing, columns):
    file = fetch("nbastatsv3_2019.tar.xz")
    with tarfile.open(file, "r:xz") as tar:
        events = pd.read_csv(
            tar.extractfile(next(m for m in tar if m.name.endswith(".csv"))),
            low_memory=False,
        )
    events = events[events.gameId.isin(missing)]
    names = pd.read_csv(
        DATA / "player_games.csv", usecols=["gameId", "team", "personId", "player"]
    )

    def norm(name):
        return re.sub("[^a-z]", "", unicodedata.normalize("NFKD", name).lower())

    rows = []
    for r in events.itertuples():
        sub = r.actionType == "Substitution"
        new = 0
        if sub:
            name = norm(r.description.split(" FOR ")[0].split(": ")[1])
            choices = names[(names.gameId == r.gameId) & (names.team == r.teamTricode)]
            match = [
                v.personId
                for v in choices.itertuples()
                if norm(v.player).endswith(name)
                or norm(v.player[0] + v.player.split()[-1]) == name
            ]
            assert len(match) == 1, (r.gameId, name, choices.player.tolist())
            new = match[0]
        clock = r.clock[2:-1].replace("M", ":")
        rows.append((r.gameId, r.period, clock, 8 if sub else 1, r.personId, new, 0))
    return (
        pd.DataFrame(rows, columns=columns),
        hashlib.sha256(file.read_bytes()).hexdigest(),
    )


def load(y):
    file = fetch(f"nbastats_{y-1}.tar.xz")
    with tarfile.open(file, "r:xz") as archive:
        member = next(m for m in archive if m.name.endswith(".csv"))
        cols = [
            "GAME_ID",
            "PERIOD",
            "PCTIMESTRING",
            "EVENTMSGTYPE",
            "PLAYER1_ID",
            "PLAYER2_ID",
            "PLAYER3_ID",
        ]
        a = pd.read_csv(archive.extractfile(member), usecols=cols, low_memory=False)[
            cols
        ]
    return a, hashlib.sha256(file.read_bytes()).hexdigest()


def reconstruct(events, rosters, actual):
    # The first substitution for a participant establishes whether they started the period.
    teams = {pid: team for team, ids in rosters.items() for pid in ids}
    active = defaultdict(set)
    subs = defaultdict(list)
    last = 0
    for period, clock, kind, p1, p2, p3 in events:
        if period <= 0:
            continue
        last = max(period, last)
        if kind == 8:
            mm, ss = clock.split(":")
            seconds = int(mm) * 60 + int(float(ss))
            team = teams.get(p1, teams.get(p2))
            subs[team, period].append((seconds, p1, p2))
        elif kind in (1, 2, 3, 4, 5, 6, 10):
            for pid in (p1, p2, p3):
                if pid in teams:
                    active[teams[pid], period].add(pid)
    if not 4 <= last <= 10:
        return
    for team in rosters:
        stints = []
        played = defaultdict(int)
        for q in range(1, last + 1):
            changes = subs[team, q]
            first = {}
            for sec, off, on in changes:
                first.setdefault(off, True)
                first.setdefault(on, False)
            unit = {p for p in first if first[p]} | (active[team, q] - first.keys())
            if len(unit) != 5 or not unit.issubset(rosters[team]):
                break
            prev = 720 if q <= 4 else 300
            for sec, off, on in changes + [(0, None, None)]:
                if sec > prev or sec < 0:
                    break
                if prev > sec:
                    stints.append((team, q, prev, sec, *sorted(unit)))
                    for p in unit:
                        played[p] += prev - sec
                if off is not None:
                    if off not in unit or on in unit or on not in rosters[team]:
                        break
                    unit.remove(off)
                    unit.add(on)
                prev = sec
            else:
                continue
            break
        else:
            err = max(abs(played[p] / 60 - actual[p]) for p in rosters[team])
            if err <= 1.05:
                yield from stints


def main():
    games = pd.read_csv(DATA / "games.csv")
    p = pd.read_csv(
        DATA / "player_games.csv", usecols=["gameId", "team", "personId", "numMinutes"]
    )
    rosters = defaultdict(lambda: defaultdict(set))
    minutes = defaultdict(dict)
    for gid, team, pid, mp in p[
        ["gameId", "team", "personId", "numMinutes"]
    ].itertuples(index=False, name=None):
        rosters[gid][team].add(pid)
        minutes[gid][pid] = mp
    stats = []
    for y in range(2011, 2026):
        g = games[games.season == y]
        path = CACHE / f"stints{y}.csv.gz"
        meta = CACHE / f"coverage{y}.json"
        if (
            path.exists()
            and meta.exists()
            and (y != 2020 or "supplement_sha" in meta.read_text())
        ):
            stats.append(json.loads(meta.read_text()))
            continue
        a, sha = load(y)
        a = a[a.GAME_ID.isin(g.gameId)].copy()
        extra_hash = ""
        missing = set(g.gameId) - set(a.GAME_ID)
        if y == 2020 and missing:
            extra, extra_hash = supplement(missing, a.columns)
            a = pd.concat([a, extra], ignore_index=True)
        assert a.GAME_ID.nunique() == len(g)
        for k in ["PLAYER1_ID", "PLAYER2_ID", "PLAYER3_ID"]:
            a[k] = a[k].fillna(0).astype(int)
        stints = []
        for gid, part in a.groupby("GAME_ID", sort=False):
            ev = part.iloc[:, 1:].itertuples(index=False, name=None)
            for row in reconstruct(ev, rosters[gid], minutes[gid]):
                stints.append((gid, *row))
        s = pd.DataFrame(
            stints, columns="gameId team period start end p1 p2 p3 p4 p5".split()
        )
        count = s.groupby(["gameId", "team"]).ngroups
        info = dict(
            season=y,
            games=len(g),
            pbp_games=a.GAME_ID.nunique(),
            events=len(a),
            stints=len(s),
            team_games=count,
            coverage=count / (2 * len(g)),
            sha256=sha,
            supplement_sha=extra_hash,
        )
        print(info, flush=True)
        s.to_csv(path, index=False)
        meta.write_text(json.dumps(info, default=int))
        stats.append(info)
    pd.DataFrame(stats).to_csv(DEST / "coverage.csv", index=False)


if __name__ == "__main__":
    main()
