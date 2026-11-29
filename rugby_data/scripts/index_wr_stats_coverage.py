"""Index which men's XV matches in the World Rugby API have detailed stats.

Usage: python index_wr_stats_coverage.py 2019 2026
Writes rugby_data/raw/world_rugby_api/stats_coverage_<start>_<end>.csv with one row per match:
match_id, date, home, away, competition, n_team_stats, n_players_with_stats.
n_team_stats >= 100 means the full Opta-style set (carries, metres, rucks...);
3-10 means a basic box score only (tries, conversions, cards).
"""
import sys, time
from pathlib import Path
import requests, pandas as pd

B = "https://api.wr-rims-prod.pulselive.com/rugby/v3/match"
EXC = ["sevens", "7s", "women", "u20", "under 20", "under-20", "girls", "olympic",
       "youth", "junior", "u18", "under 18", "u19", "under 19"]
OUT = Path(__file__).resolve().parents[1] / "raw" / "world_rugby_api"

def get(url, **params):
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, timeout=30); r.raise_for_status(); return r.json()
        except requests.RequestException:
            time.sleep(2 * (attempt + 1))
    return None

def main(y0, y1):
    rows = []
    for y in range(y0, y1 + 1):
        pg = 0
        while True:
            d = get(B, language="en", pageSize=100, page=pg, statuses="C",
                    startDate=f"{y}-01-01", endDate=f"{y}-12-31")
            if not d: break
            for m in d["content"]:
                comp = " | ".join(e.get("label", "") for e in (m.get("events") or []))
                if m.get("sport") != "MRU" or any(k in comp.lower() for k in EXC): continue
                s = get(f"{B}/{m['matchId']}/stats") or {}
                ts = s.get("teamStats") or []
                rows.append({
                    "match_id": m["matchId"], "date": m["time"]["label"],
                    "home": m["teams"][0]["name"], "away": m["teams"][1]["name"],
                    "competition": comp,
                    "n_team_stats": len(ts[0].get("stats") or {}) if ts else 0,
                    "n_players_with_stats": sum(len(t.get("playerStats") or []) for t in ts),
                })
                time.sleep(0.1)
            pg += 1
            if pg >= d["pageInfo"]["numPages"]: break
        yr = [r for r in rows if r["date"].startswith(str(y))]
        print(f"{y}: {len(yr)} men's XV, {sum(r['n_team_stats'] >= 100 for r in yr)} with full stats", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"stats_coverage_{y0}_{y1}.csv", index=False)
    print(f"Total: {len(df)} men's XV, {(df.n_team_stats >= 100).sum()} with full stats")

if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
