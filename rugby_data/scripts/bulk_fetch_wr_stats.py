"""Bulk-pull World Rugby API match data for every match in a coverage index.

Usage:
    python bulk_fetch_wr_stats.py stats_coverage_2019_2026.csv [--min-stats 100]

Reads the index written by index_wr_stats_coverage.py. For each match with
n_team_stats >= --min-stats it fetches /stats and /summary, caching raw JSON
under rugby_data/raw/world_rugby_api/matches/<match_id>/ so reruns skip
matches already downloaded.

Writes to rugby_data/processed/:
    wr_team_match_stats.csv    one row per (match, team): ~150 team stats + score
    wr_player_match_stats.csv  one row per (match, player): ~120 stats + minutes,
                               shirt number, position, stable World Rugby player_id
    wr_lineups.csv             one row per (match, squad member) incl. unused subs

Home team = teams[0], matching ELOR/fetch_results.py.
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import requests

B = "https://api.wr-rims-prod.pulselive.com/rugby/v3/match"
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw" / "world_rugby_api"
CACHE = RAW / "matches"
PROC = ROOT / "processed"


def get(url):
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            time.sleep(2 * (attempt + 1))
    return None


def cached(match_id, endpoint):
    f = CACHE / match_id / f"{endpoint}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    js = get(f"{B}/{match_id}/{endpoint}")
    if js is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(js), encoding="utf-8")
        time.sleep(0.1)
    return js


def num(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def parse(match_id, meta, stats, summary):
    m = stats["match"]
    teams = [t["name"] for t in m["teams"]]
    team_ids = [t["id"] for t in m["teams"]]
    scores = m.get("scores") or [None, None]
    base = {"match_id": match_id, "date": meta["date"], "competition": meta["competition"]}

    team_rows, player_rows, lineup_rows = [], [], []
    side_of = {}
    for i, ts in enumerate(stats["teamStats"]):
        o = 1 - i
        ctx = {**base, "team": teams[i], "team_id": team_ids[i], "opponent": teams[o],
               "is_home": int(i == 0)}
        team_rows.append({**ctx, "points_for": scores[i], "points_against": scores[o],
                          **ts.get("stats", {})})
        for e in ts.get("playerStats") or []:
            p = e["player"]
            side_of[p["id"]] = i
            player_rows.append({**ctx, "player_id": p["id"], "player": p["name"]["display"],
                                "number": num(e.get("number")), "position": e.get("positionLabel"),
                                **e.get("stats", {})})

    # Summary's team order isn't guaranteed to match stats, so assign side by player_id
    # where possible and fall back to summary order.
    for j, t in enumerate((summary or {}).get("teams", [])):
        for e in (t.get("teamList") or {}).get("list") or []:
            p = e["player"]
            i = side_of.get(p["id"], j)
            lineup_rows.append({**base, "team": teams[i], "is_home": int(i == 0),
                                "player_id": p["id"], "player": p["name"]["display"],
                                "number": num(e.get("number")), "position": e.get("positionLabel"),
                                "is_forward": p.get("isForward"),
                                "height_cm": p.get("height") or None,
                                "weight_kg": p.get("weight") or None,
                                "dob": (p.get("dob") or {}).get("label")})
    return team_rows, player_rows, lineup_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index")
    ap.add_argument("--min-stats", type=int, default=100)
    a = ap.parse_args()

    idx = pd.read_csv(RAW / a.index)
    todo = idx[idx.n_team_stats >= a.min_stats]
    print(f"{len(todo)} matches with >= {a.min_stats} team stats")

    T, P, L, failed = [], [], [], []
    for k, r in enumerate(todo.itertuples(), 1):
        s, su = cached(r.match_id, "stats"), cached(r.match_id, "summary")
        if not s or not s.get("teamStats"):
            failed.append(r.match_id)
            continue
        t, p, l = parse(r.match_id, r._asdict(), s, su)
        T += t; P += p; L += l
        if k % 200 == 0:
            print(f"  {k}/{len(todo)}", flush=True)

    team = pd.DataFrame(T)
    play = pd.DataFrame(P)
    lin = pd.DataFrame(L)
    team.to_csv(PROC / "wr_team_match_stats.csv", index=False)
    play.to_csv(PROC / "wr_player_match_stats.csv", index=False)
    lin.to_csv(PROC / "wr_lineups.csv", index=False)

    # Reconciliation: player sums should equal team totals for core volume stats.
    bad = 0
    for stat in ("Carries", "Metres", "Tackles"):
        if stat not in play or stat not in team:
            continue
        ps = play.groupby(["match_id", "team"])[stat].sum()
        tt = team.set_index(["match_id", "team"])[stat]
        diff = (ps.reindex(tt.index).fillna(0) - tt.fillna(0)).abs()
        n = int((diff > 0.05 * tt.abs().clip(lower=20)).sum())     # >5% off (metres round per player)
        bad += n
        print(f"  {stat}: {n} of {len(tt)} team-matches where player sum != team total")
    print(f"Wrote {len(team)} team rows, {len(play)} player rows, {len(lin)} lineup rows; "
          f"{len(failed)} failed")


if __name__ == "__main__":
    main()
