"""Pull one match's official (Opta) stats from the World Rugby API into CSVs.

Usage:
    python fetch_wr_match.py <match_id>

match_id is the UUID in a world.rugby match URL, e.g.
https://www.world.rugby/beta/en/match/5dd5bcc0-29dc-4855-bf16-744cc913c569

Writes to rugby_data/raw/world_rugby_api/<date>_<home>_v_<away>/:
    raw_*.json        untouched API responses (stats, timeline, summary)
    team_stats.csv    one row per stat, one column per team (153 Opta team stats)
    player_stats.csv  one row per player who featured, one column per stat
    timeline.csv      tries, conversions, cards, subs with minute and player name
    lineups.csv       full 23 per side with shirt number and position
"""
import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd

API = "https://api.wr-rims-prod.pulselive.com/rugby/v3/match/{id}/{endpoint}"
OUT_ROOT = Path(__file__).resolve().parents[1] / "raw" / "world_rugby_api"


def get(match_id, endpoint):
    req = urllib.request.Request(
        API.format(id=match_id, endpoint=endpoint), headers={"User-Agent": "Mozilla/5.0"}
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def main(match_id):
    data = {ep: get(match_id, ep) for ep in ("stats", "timeline", "summary")}
    match = data["stats"]["match"]
    teams = [t["name"] for t in match["teams"]]
    date = match["time"]["label"]
    slug = f"{date}_{teams[0]}_v_{teams[1]}".replace(" ", "_")
    out = OUT_ROOT / slug
    out.mkdir(parents=True, exist_ok=True)

    for ep, js in data.items():
        (out / f"raw_{ep}.json").write_text(json.dumps(js, indent=1), encoding="utf-8")

    # Team stats: wide, stat x team. API team order matches match["teams"].
    ts = data["stats"]["teamStats"]
    team_df = pd.DataFrame({teams[i]: ts[i]["stats"] for i in range(2)})
    team_df.index.name = "stat"
    team_df.sort_index().to_csv(out / "team_stats.csv")

    # Player lookup from lineups (summary), used to name timeline events.
    names, lineup_rows = {}, []
    for i, t in enumerate(data["summary"]["teams"]):
        for e in t["teamList"]["list"]:
            p = e["player"]
            names[p["id"]] = names[p.get("altId")] = p["name"]["display"]
            lineup_rows.append({
                "team": teams[i], "number": (int(e["number"]) if e.get("number") else None), "position": e["positionLabel"],
                "player": p["name"]["display"], "player_id": p["id"],
                "height_cm": p.get("height") or None, "weight_kg": p.get("weight") or None,
                "dob": (p.get("dob") or {}).get("label"),
            })
    # Summary team order is not guaranteed to match stats; set team from stats side below.
    lineups = pd.DataFrame(lineup_rows)

    player_rows = []
    for i in range(2):
        for e in ts[i]["playerStats"]:
            p = e["player"]
            names.setdefault(p["id"], p["name"]["display"])
            player_rows.append({
                "team": teams[i], "number": (int(e["number"]) if e.get("number") else None), "position": e["positionLabel"],
                "player": p["name"]["display"], "player_id": p["id"], **e["stats"],
            })
    players = pd.DataFrame(player_rows).sort_values(["team", "number"])
    players.to_csv(out / "player_stats.csv", index=False)

    # Correct lineup team labels using player_stats (authoritative side assignment).
    side = dict(zip(players["player_id"], players["team"]))
    lineups["team"] = lineups["player_id"].map(side).fillna(lineups["team"])
    lineups.sort_values(["team", "number"]).to_csv(out / "lineups.csv", index=False)

    tl_rows = []
    for e in data["timeline"]["timeline"]:
        tl_rows.append({
            "half": {"L1": 1, "LHT": "HT", "L2": 2}.get(e["phase"], e["phase"]),
            "clock": e["time"]["label"], "secs": e["time"]["secs"],
            "event": e["typeLabel"], "team": teams[e["teamIndex"]] if e["type"] != "MS" else None,
            "points": e["points"] or 0,
            "player": names.get(e["playerId"], e["playerId"]),
        })
    tl = pd.DataFrame(tl_rows)
    tl.to_csv(out / "timeline.csv", index=False)

    # Sanity checks: timeline points and player sums should reconcile with team totals.
    for t in teams:
        tl_pts = tl.loc[tl["team"] == t, "points"].sum()
        api_pts = team_df.loc["Points", t]
        print(f"{t}: timeline points {tl_pts}, team-stat points {api_pts:.0f}")
    for stat in ("Carries", "Metres", "Tackles", "Offload", "DefendersBeaten"):
        for t in teams:
            ps = players.loc[players["team"] == t, stat].sum()
            print(f"  {stat:16s} {t:14s} players sum {ps:.0f} vs team {team_df.loc[stat, t]:.0f}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1])
