"""Build the 15-season extension independently of the original pilot."""
from pathlib import Path
from datetime import datetime
import re
import subprocess
import time
import unicodedata

import pandas as pd
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[2] / "data"
RAW = ROOT / "raw/history"
OUT = ROOT / "history"
YEARS = range(2011, 2026)
TEAMS = dict(
    enumerate(
        "ATL BOS CLE NOP CHI DAL DEN GSW HOU LAC LAL MIA MIL MIN BKN NYK ORL IND PHI PHX POR SAC SAS OKC TOR UTA MEM WAS DET CHA".split(),
        1610612737,
    )
)
ALIASES = dict(NJN="BKN", BRK="BKN", CHO="CHA", PHO="PHX", NOH="NOP")
COUNTS = {2012: 990, 2013: 1229, 2020: 1059, 2021: 1080}


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    base = "https://www.kaggle.com/api/v1/datasets/download/eoinamoore/historical-nba-data-and-player-box-scores/"
    sources = {f"{n}.csv": base + n + ".csv" for n in ["Games", "PlayerStatistics"]}
    for y in YEARS:
        sources[
            f"{y}.html"
        ] = f"https://www.basketball-reference.com/leagues/NBA_{y}_transactions.html"
    for name, url in sources.items():
        dst = RAW / name
        if not dst.exists():
            tmp = dst.with_suffix(".part")
            subprocess.run(
                ["curl", "-fsSL", "--retry", "2", url, "-o", str(tmp)], check=True
            )
            tmp.replace(dst)
            time.sleep(4)


def boxscores():
    g = pd.read_csv(RAW / "Games.csv", low_memory=False)
    g = g[g.gameId.between(21000000, 22499999)].copy()
    g["season"] = g.gameId // 100000 + 1801
    g["date"] = g.gameDateTimeEst.str[:10]
    for side in ["home", "away"]:
        g[side] = g[side + "teamId"].map(TEAMS)
        g[side + "_pts"] = g[side + "Score"].astype(int)
    # Verified against Basketball Reference box scores (see README).
    for game, side, score in [
        (21000028, "away", 91),
        (21100676, "home", 102),
        (21700732, "away", 102),
    ]:
        g.loc[g.gameId.eq(game), side + "_pts"] = score
    g = g["season gameId date away home away_pts home_pts".split()].sort_values(
        ["date", "home"]
    )
    assert g.groupby("season").size().to_dict() == {
        y: COUNTS.get(y, 1230) for y in YEARS
    }
    cols = "gameId personId firstName lastName playerteamId home numMinutes points assists reboundsTotal steals blocks turnovers fieldGoalsMade fieldGoalsAttempted threePointersMade threePointersAttempted freeThrowsMade freeThrowsAttempted reboundsOffensive reboundsDefensive foulsPersonal plusMinusPoints".split()
    chunks = pd.read_csv(
        RAW / "PlayerStatistics.csv",
        usecols=cols,
        chunksize=100000,
        dtype={"numMinutes": str},
    )
    p = pd.concat([c[c.gameId.isin(g.gameId)] for c in chunks], ignore_index=True)
    p["team"] = p.playerteamId.map(TEAMS)
    lookup = g.set_index("gameId")
    for flag, side in [(1, "home"), (0, "away")]:
        idx = p.home.eq(flag)
        p.loc[idx, "team"] = p.loc[idx, "gameId"].map(lookup[side])
    p["player"] = (p.firstName.fillna("") + " " + p.lastName).str.strip()
    p["numMinutes"] = pd.to_numeric(p.numMinutes)
    p = p[p.numMinutes.notna() | p.points.gt(0)].copy()
    p = g[["season", "date", "gameId"]].merge(
        p[["gameId", "team", "personId", "player"] + cols[6:]], on="gameId"
    )
    p["personId"] = p.personId.astype("int64")
    assert not p.duplicated(["gameId", "personId"]).any() and not p.isna().any().any()
    assert (
        g.gameId.is_unique
        and not g.isna().any().any()
        and (g.home_pts != g.away_pts).all()
    )
    totals = p.groupby(["gameId", "team"]).points.sum()
    for side in ["home", "away"]:
        scores = g.set_index(["gameId", side])[side + "_pts"]
        assert scores.eq(totals.reindex(scores.index).values).all()
    return g, p


def transactions(g):
    deals, moves = [], []
    for y in YEARS:
        games = g[g.season == y]
        soup = BeautifulSoup((RAW / f"{y}.html").read_text(), "html.parser")
        for day in soup.select("ul.page_index > li"):
            if " traded " not in day.text:
                continue
            date = (
                datetime.strptime(day.span.text.strip(), "%B %d, %Y").date().isoformat()
            )
            if not games.date.min() <= date <= games.date.max():
                continue
            for i, par in enumerate(day.select("p")):
                if " traded " not in par.text or "trade completely voided" in par.text:
                    continue
                deal = f"{date}-{i:02}"
                # Parentheses identify future pick selections, not players moved today.
                html = re.sub(r"\([^()]*was later selected\)", "", str(par))
                links = BeautifulSoup(html, "html.parser").find_all("a")
                teams = []
                players = []
                for a in links:
                    if "/teams/" in a["href"]:
                        t = a["href"].split("/")[2]
                        teams.append(ALIASES.get(t, t))
                    elif "/players/" in a["href"]:
                        players.append((len(teams), a.text, Path(a["href"]).stem))
                assert len(teams) >= 2 and len(teams) % 2 == 0, par.text[:150]
                deals.append(
                    (y, date, deal, "|".join(sorted(set(teams))), len(players))
                )
                for k, name, ref in players:
                    if not k % 2:
                        assert len(teams) == 2 and k == 2, (deal, name)
                        src, dst = teams[1], teams[0]
                    else:
                        src, dst = teams[k - 1 : k + 1]
                    moves.append((y, date, deal, src, dst, name, ref))
    return (
        pd.DataFrame(deals, columns="season date deal_id teams player_count".split()),
        pd.DataFrame(
            moves,
            columns="season date deal_id from_team to_team player bref_id".split(),
        ),
    )


def normalized(name):
    s = unicodedata.normalize("NFKD", name.lower()).encode("ascii", "ignore").decode()
    return re.sub("[^a-z]", "", re.sub(r" (jr\.?|sr\.?|ii|iii|iv)$", "", s))


def link(m, p):
    names = p[["personId", "player"]].drop_duplicates()
    keys = names.groupby(names.player.map(normalized)).personId.unique()
    ids = {k: v[0] for k, v in keys.items() if len(v) == 1}
    overrides = dict(
        bambamo01=1628964,
        mitchto02=203502,
        hilarne01=2403,
        pleisti01=202353,
        kanteen01=202683,
        asikom01=201600,
        mykhasv01=1629004,
        hernaju01=1627823,
        iwundwe01=1628411,
        martike04=1630231,
    )
    m["personId"] = (
        m.bref_id.map(overrides)
        .fillna(m.player.map(normalized).map(ids))
        .astype("Int64")
    )
    assert m.groupby("bref_id").personId.nunique().max() == 1
    assert m.groupby("personId").bref_id.nunique().max() == 1
    stats = [
        "numMinutes",
        "points",
        "reboundsTotal",
        "assists",
        "steals",
        "blocks",
        "turnovers",
    ]
    history = dict(tuple(p.groupby(["season", "personId"])))
    features = []
    for row in m.itertuples():
        games = history.get((row.season, row.personId), p.iloc[:0])
        prior = games[games.date < row.date]
        features.append(
            {
                "prior_games": len(prior) if pd.notna(row.personId) else None,
                **{
                    "prior_avg_" + col: value
                    for col, value in prior[stats].mean().items()
                },
            }
        )
    return m.join(pd.DataFrame(features))


def windows(g, m):
    sides = []
    for side, opp in [("home", "away"), ("away", "home")]:
        sides.append(g.assign(team=g[side], margin=g[side + "_pts"] - g[opp + "_pts"]))
    logs = dict(tuple(pd.concat(sides).sort_values("date").groupby(["season", "team"])))
    active = m.dropna(subset=["personId"])
    events = pd.concat(
        [
            active.assign(team=active.from_team, sign=-1),
            active.assign(team=active.to_team, sign=1),
        ]
    )
    events["net"] = events.groupby(
        ["season", "date", "team", "personId"]
    ).sign.transform("sum")
    events = events[events.net.ne(0)]
    assert events.net.abs().eq(1).all()
    rows = []
    for (season, date, team), group in events.groupby(["season", "date", "team"]):
        games = logs[season, team]
        pre = games[games.date < date].tail(10)
        post = games[games.date > date].head(10)
        if min(len(pre), len(post)) < 10:
            continue
        other = (
            events.team.eq(team)
            & events.date.ne(date)
            & events.date.between(pre.date.min(), post.date.max())
        )
        row = dict(
            season=season,
            date=date,
            team=team,
            deal_ids="|".join(sorted(group.deal_id.unique())),
        )
        for key, sign in [("incoming", 1), ("outgoing", -1)]:
            players = group[group.sign == sign]
            row[key] = " | ".join(players.player)
            row[key + "_count"] = len(players)
            row[key + "_with_stats"] = players.prior_games.gt(0).sum()
            row[key + "_ppg_sum"] = players.prior_avg_points.sum(min_count=len(players))
        rows.append(
            dict(
                **row,
                pre_wins=pre.margin.gt(0).sum(),
                pre_margin=pre.margin.mean(),
                post_wins=post.margin.gt(0).sum(),
                post_margin=post.margin.mean(),
                margin_change=post.margin.mean() - pre.margin.mean(),
                other_trade_in_window=int(other.any()),
            )
        )
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    download()
    g, p = boxscores()
    d, m = transactions(g)
    m = link(m, p)
    w = windows(g, m)
    tables = dict(games=g, player_games=p, deals=d, moves=m, trade_windows=w)
    summary = pd.DataFrame(
        {name: df.groupby("season").size() for name, df in tables.items()}
    )
    summary["linked_moves"] = m.personId.notna().groupby(m.season).sum()
    summary["moves_with_prior_stats"] = m.prior_games.gt(0).groupby(m.season).sum()
    assert summary.index.tolist() == list(YEARS) and (summary > 0).all().all()
    assert not m.duplicated(["deal_id", "bref_id"]).any()
    assert set(m.from_team) | set(m.to_team) == set(TEAMS.values())
    assert g[g.season.eq(2025)].merge(pd.read_csv(ROOT / "games.csv")).shape[0] == 1230
    for name, df in tables.items():
        df.to_csv(OUT / (name + ".csv"), index=False, float_format="%.10g")
    summary.to_csv(OUT / "coverage.csv")
    print(summary.sum(), p.personId.nunique(), "players")


if __name__ == "__main__":
    main()
