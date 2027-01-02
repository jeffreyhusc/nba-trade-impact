"""Build 2024-25 regular season scores and team trade windows with Python 3.9+."""
import csv
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parents[2] / "data"
RAW = DATA / "raw" / "2025"
ALIASES = {"BRK": "BKN", "CHO": "CHA", "PHO": "PHX"}
MONTHS = "october november december january february march april".split()


def read(name):
    with (DATA / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (DATA / name).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect():
    RAW.mkdir(parents=True, exist_ok=True)
    games = []
    for month in MONTHS:
        path = RAW / (month + ".html")
        if not path.exists():
            url = f"https://www.basketball-reference.com/leagues/NBA_2025_games-{month}.html"
            page = subprocess.check_output(["curl", "-fsSL", "--max-time", "60", url])
            if b'data-stat="visitor_pts"' not in page:
                raise ValueError(url)
            path.write_bytes(page)
            time.sleep(4)
        for row in path.read_text().split("</tr>"):
            match = re.search(r'data-stat="date_game" csk="(\d{8})', row)
            if not match:
                continue
            d = match[1]
            if d == "20241217" or d > "20250413":  # Cup final and postseason
                continue
            teams = re.findall(r'/teams/([A-Z]{3})/2025.html', row)
            scores = re.findall(r'data-stat="(?:visitor|home)_pts"[^>]*>(\d+)<', row)
            if len(scores) != 2:
                continue
            away, home = (ALIASES.get(t, t) for t in teams)
            games.append(dict(date=f"{d[:4]}-{d[4:6]}-{d[6:]}", away=away,
                              home=home, away_pts=scores[0], home_pts=scores[1]))
    return sorted(games, key=lambda g: (g["date"], g["home"]))


def build(games, moves):
    logs = defaultdict(list)
    for g in games:
        margin = int(g["home_pts"]) - int(g["away_pts"])
        if not margin or g["home"] == g["away"]:
            raise ValueError(g)
        logs[g["home"]].append((g["date"], margin))
        logs[g["away"]].append((g["date"], -margin))
    for log in logs.values():
        log.sort()
    counts = {t: len(set(d for d, _ in log)) for t, log in logs.items()}
    if len(games) != 1230 or len(counts) != 30 or set(counts.values()) != {82}:
        raise ValueError((len(games), counts))

    events = defaultdict(Counter)
    for m in moves:
        for key, sign in [("from_team", -1), ("to_team", 1)]:
            team = m[key]
            if team not in logs:
                raise ValueError(m)
            events[m["date"], team][m["player"]] += sign

    rows = []
    for (date, team), net in sorted(events.items()):
        if not any(net.values()):
            continue
        before = [(d, x) for d, x in logs[team] if d < date][-10:]
        after = [(d, x) for d, x in logs[team] if d > date][:10]
        if len(before) != 10 or len(after) != 10:
            raise ValueError((date, team))
        pre, post = [[x for _, x in period] for period in (before, after)]
        other = any(t == team and before[0][0] <= d <= after[-1][0] and d != date
                    for d, t in events)
        rows.append(dict(date=date, team=team,
                         incoming=" | ".join(p for p in net if net[p] > 0),
                         outgoing=" | ".join(p for p in net if net[p] < 0),
                         pre_wins=sum(x > 0 for x in pre), pre_margin=mean(pre),
                         post_wins=sum(x > 0 for x in post), post_margin=mean(post),
                         margin_change=round(mean(post)-mean(pre), 1),
                         other_trade_in_window=int(other)))
    return rows


if __name__ == "__main__":
    games = collect() if "--collect" in sys.argv else read("games.csv")
    moves = read("moves.csv")
    rows = build(games, moves)
    if "--collect" in sys.argv:
        save("games.csv", games)
    save("trade_windows.csv", rows)
    print(len(games), "games,", len(moves), "moves,", len(rows), "team dates,",
          sum(r["other_trade_in_window"] for r in rows), "with nearby trades")
