"""
Build the "modern era" (2018-2025) player pool for Undefeated XV from the
real, already-computed ratings in ../Player Impact Model/data/output.

Rating basis: player_reconciled_rating.csv `total_rating` (SPM/RAPM
reconciled per-player rating), converted to a 1-100 display scale
(55-100 in practice, since every player here is a real professional/
international - nobody in the pool is a true "1") via percentile rank
WITHIN each position group, so positions with naturally different
impact scales (e.g. props vs fly-halves) are comparable.

Only players who have represented one of the ten Tier 1 test nations
present in this dataset are included, so every modern player has a
"nation" for the chemistry mechanic, matching how the legends layer works.
"""
import csv
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
SRC = BASE.parent.parent / "Player Impact Model" / "data" / "output"
# Position here is ONLY used to group players fairly for percentile scaling
# (props vs fly-halves have different impact scales) — the game itself
# displays whatever position Wikipedia's squad data says, not this one. So
# gating inclusion on a high position-classifier confidence was wrong: it
# silently dropped real players with real ratings (e.g. Antoine Dupont,
# rated above the 90th percentile, was excluded at confidence 0.6 because
# the position *classifier* wasn't confident, even though his rating was
# solid). Take the best-available position guess regardless of confidence.
POSITION_CONFIDENCE_MIN = 0.0

NATIONS = {
    "Argentina", "Australia", "England", "France", "Ireland",
    "Italy", "New Zealand", "Scotland", "South Africa", "Wales",
}


def load_ratings():
    rows = list(csv.DictReader(open(SRC / "player_reconciled_rating.csv", encoding="utf-8")))
    return {r["player_name"]: float(r["total_rating"]) for r in rows}


def load_positions():
    rows = list(csv.DictReader(open(SRC / "player_positions.csv", encoding="utf-8")))
    out = {}
    for r in rows:
        if float(r["confidence"]) >= POSITION_CONFIDENCE_MIN:
            out[r["player_name"]] = r["position"]
    return out


def load_nations_and_matches():
    rows = list(csv.DictReader(open(SRC / "player_leaderboard.csv", encoding="utf-8")))
    nation_map = {}
    matches_map = {}
    for r in rows:
        teams = [t.strip() for t in r["teams"].split(",")]
        nation = next((t for t in teams if t in NATIONS), None)
        if nation:
            nation_map[r["player_name"]] = nation
        matches_map[r["player_name"]] = int(r["matches_played"])
    return nation_map, matches_map


RATING_FLOOR = 55
RATING_CEIL = 100


def percentile_to_rating(sorted_values, value):
    n = len(sorted_values)
    if n == 1:
        rank = 1.0
    else:
        lo = sum(1 for v in sorted_values if v < value)
        rank = lo / (n - 1)
    return round(RATING_FLOOR + rank * (RATING_CEIL - RATING_FLOOR))


def main():
    ratings = load_ratings()
    positions = load_positions()
    nation_map, matches_map = load_nations_and_matches()

    pool = []
    for name, pos in positions.items():
        if name not in ratings or name not in nation_map:
            continue
        pool.append({
            "name": name,
            "nation": nation_map[name],
            "position": pos,
            "era_start": 2018,
            "era_end": 2025,
            "matches_played": matches_map.get(name),
            "raw_rating": ratings[name],
            "source_notes": "Player Impact Model reconciled SPM/RAPM rating, "
                             "player_reconciled_rating.csv (own computed data)",
        })

    by_position = {}
    for p in pool:
        by_position.setdefault(p["position"], []).append(p["raw_rating"])
    for values in by_position.values():
        values.sort()

    for p in pool:
        p["rating"] = percentile_to_rating(by_position[p["position"]], p["raw_rating"])
        del p["raw_rating"]

    pool.sort(key=lambda p: (-p["rating"], p["name"]))

    out_path = BASE / "modern_players.json"
    out_path.write_text(json.dumps(pool, indent=2), encoding="utf-8")

    counts = {}
    for p in pool:
        counts[p["position"]] = counts.get(p["position"], 0) + 1
    print(f"Wrote {len(pool)} modern players to {out_path}")
    for pos, n in sorted(counts.items()):
        print(f"  {pos}: {n}")


if __name__ == "__main__":
    main()
