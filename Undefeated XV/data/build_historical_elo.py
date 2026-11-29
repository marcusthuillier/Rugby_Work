"""
Builds data/historical_elo.json: each nation's real Elo rating as of right
before each Rugby World Cup actually kicked off (1987-2023), pulled from
your own ELOR model's full time series (ELOR/data/output/elo_history.csv),
not today's snapshot.

History Mode uses this so "how strong was 1991 Western Samoa" is judged by
Elo as it stood in 1991, not by today's rating — closing the gap flagged in
the README as a known limitation. Test Campaign and Rugby World Cup 2027
still use current Elo (opponents.json / rwc2027.json) since those are
about today's teams / a tournament that hasn't been played yet.

For each nation, we take the most recent Elo entry on or before the
tournament's real opening date. A handful of nations have no Elo history at
all (e.g. Ivory Coast) — left out here, still covered by History Mode's own
ELO_FALLBACK constant.
"""
import csv
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
ELO_HISTORY = BASE.parent.parent / "ELOR" / "data" / "output" / "elo_history.csv"
RESULTS_DIR = BASE / "rwc_results"

NATION_ALIASES = {
    "Western Samoa": "Samoa",
    "United States": "USA",
}

# Real opening-match dates for every Rugby World Cup held so far.
RWC_START_DATES = {
    1987: "1987-05-22",
    1991: "1991-10-03",
    1995: "1995-05-25",
    1999: "1999-10-01",
    2003: "2003-10-10",
    2007: "2007-09-07",
    2011: "2011-09-09",
    2015: "2015-09-18",
    2019: "2019-09-20",
    2023: "2023-09-08",
}


def norm_nation(n):
    return NATION_ALIASES.get(n, n)


def load_elo_history():
    by_team = {}
    with open(ELO_HISTORY, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_team.setdefault(row["Team"], []).append((row["Date"], float(row["ELO"])))
    for team in by_team:
        by_team[team].sort()
    return by_team


def elo_before(by_team, team, cutoff_date):
    entries = by_team.get(team)
    if not entries:
        return None
    best = None
    for date, elo in entries:
        if date <= cutoff_date:
            best = elo
        else:
            break
    return best


def nations_used():
    nations = set()
    for f in RESULTS_DIR.glob("results_*.json"):
        data = json.loads(f.read_text(encoding="utf-8"))
        for t in data.values():
            for p in t["pools"]:
                nations.update(t2 for t2 in p["standings"])
            nations.update(m["loser"] for m in t["quarterfinals"])
            nations.update(m["loser"] for m in t["semifinals"])
            nations.add(t["final"]["winner"])
    return {norm_nation(n) for n in nations}


def main():
    by_team = load_elo_history()
    nations = nations_used()

    out = {}
    missing = []
    for year, start_date in RWC_START_DATES.items():
        year_map = {}
        for nation in sorted(nations):
            elo = elo_before(by_team, nation, start_date)
            if elo is None:
                missing.append((year, nation))
                continue
            year_map[nation] = round(elo, 1)
        out[str(year)] = year_map

    (BASE / "historical_elo.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"Wrote historical_elo.json for {len(out)} tournaments, {len(nations)} nations")
    for year in sorted(out):
        top = sorted(out[year].items(), key=lambda kv: -kv[1])[:3]
        print(f"  {year}: top 3 = " + ", ".join(f"{n} {e}" for n, e in top))
    if missing:
        print(f"\nNo Elo history before their tournament for: {sorted(set(missing))}")


if __name__ == "__main__":
    main()
