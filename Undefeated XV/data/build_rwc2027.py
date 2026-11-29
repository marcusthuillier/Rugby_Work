"""
Builds data/rwc2027.json — the real pool draw for the 2027 Rugby World Cup
(Australia, first-ever 24-team format, 6 pools of 4), for the "Rugby World
Cup" campaign mode. Drawn 3 December 2025; sourced from Wikipedia's "2027
Men's Rugby World Cup" article and World Rugby's own draw coverage.

Elo per team is a snapshot of your own ELOR model's full ranking
(ELOR/data/output/get_rank.csv) — used in-game to seed the knockout rounds,
since the actual 2027 results obviously don't exist yet.
"""
import csv
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
ELOR_RANK = BASE.parent.parent / "ELOR" / "data" / "output" / "get_rank.csv"

POOLS = {
    "A": ["New Zealand", "Australia", "Chile", "Hong Kong China"],
    "B": ["South Africa", "Italy", "Georgia", "Romania"],
    "C": ["Argentina", "Fiji", "Spain", "Canada"],
    "D": ["Ireland", "Scotland", "Uruguay", "Portugal"],
    "E": ["France", "Japan", "USA", "Samoa"],
    "F": ["England", "Wales", "Tonga", "Zimbabwe"],
}


def main():
    rows = list(csv.DictReader(open(ELOR_RANK, encoding="utf-8")))
    elo_map = {r["Team"]: float(r["ELO"]) for r in rows}

    missing = [t for pool in POOLS.values() for t in pool if t not in elo_map]
    if missing:
        print(f"WARNING: no current Elo for: {missing}")

    out = {
        "drawDate": "2025-12-03",
        "pools": {
            pool: [{"nation": t, "elo": round(elo_map.get(t, 1400))} for t in teams]
            for pool, teams in POOLS.items()
        },
    }
    (BASE / "rwc2027.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Wrote rwc2027.json")
    for pool, teams in POOLS.items():
        line = ", ".join(f"{t}({round(elo_map.get(t, 1400))})" for t in teams)
        print(f"  Pool {pool}: {line}")


if __name__ == "__main__":
    main()
