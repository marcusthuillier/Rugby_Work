"""
build_dataset.py
Consolidates RugbyPass match metadata (home/away/scores across all 8 collected
competitions) and per-player box-score stats into the two tables the impact
models need:

  data/output/matches.csv        one row per match: game_id, competition, date,
                                  home_team, away_team, home_score, away_score, margin
  data/output/player_match_wide.csv   one row per (game_id, player_name, team):
                                  all 13 stat categories as columns, plus a
                                  `side` column ("home"/"away")

Run from this directory: python build_dataset.py
"""
import os
import json
import glob
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RUGBYPASS_RAW = os.path.join(ROOT, "rugby_data", "raw", "rugbypass")
STATS_CSV = os.path.join(ROOT, "rugby_data", "processed", "rugbypass_player_match_stats.csv")
OUT_DIR = os.path.join(HERE, "data", "output")

MATCH_FILES = [
    "rugbypass_champions_cup_matches.json",   # Champions Cup + Challenge Cup mixed
    "rugbypass_six_nations_matches.json",
    "rugbypass_rugby_championship_matches.json",
    "rugbypass_urc_matches.json",
    "rugbypass_rugby_world_cup_matches.json",
    "rugbypass_top14_matches.json",
    "rugbypass_premiership_matches.json",
    "rugbypass_super_rugby_matches.json",
]

STAT_COLS = [
    "carries", "carries_metres", "clean_breaks", "offloads",
    "defenders_beaten", "tries", "try_assists",
    "completed_tackles", "missed_tackles", "dominant_tackles",
    "turnovers_won", "turnovers_conceded", "passes",
    "kicking_points", "penalties_conceded", "lineouts_won", "yellow_cards",
]
# "points" (raw, from the widget) is NOT used directly -- summed per team it's
# essentially identical to the actual final score (verified: median team-level
# discrepancy is 0), so using it as a feature would let the model "predict"
# margin from a near-restatement of margin itself, not from genuine process
# stats. kicking_points = points - 5*tries isolates just the goal-kicking
# contribution (conversions/penalties/drop goals), which is the actual signal
# this was added for (see the fly-half blind spot in README.md), without the
# circularity.


def build_matches():
    rows = []
    for fname in MATCH_FILES:
        path = os.path.join(RUGBYPASS_RAW, fname)
        if not os.path.exists(path):
            print(f"  (skip) {fname}: not found")
            continue
        with open(path, encoding="utf-8") as f:
            matches = json.load(f)
        for m in matches:
            rows.append({
                "game_id": int(m["game_id"]),
                "competition": m["competition"],
                "date": m.get("date_iso"),
                "home_team": m["home_team"],
                "away_team": m["away_team"],
                "home_score": m["home_score"],
                "away_score": m["away_score"],
            })
        print(f"  {fname}: {len(matches)} matches")

    df = pd.DataFrame(rows).drop_duplicates(subset=["game_id"])
    df["margin"] = df["home_score"] - df["away_score"]
    return df


def build_player_match_wide(matches_df):
    stats = pd.read_csv(STATS_CSV)
    stats["game_id"] = stats["game_id"].astype(int)

    # Only keep stat rows for matches we have metadata for (i.e. real short-id
    # matches with a confirmed home/away/score, not zero-stat/long-id ones)
    stats = stats[stats["game_id"].isin(matches_df["game_id"])]

    wide = stats.pivot_table(
        index=["game_id", "player_name", "team"],
        columns="stat_name", values="stat_value", aggfunc="first",
    ).reset_index()
    for col in ["points", "tries"]:
        if col not in wide.columns:
            wide[col] = 0
    wide["kicking_points"] = (wide["points"].fillna(0) - 5 * wide["tries"].fillna(0)).clip(lower=0)
    for col in STAT_COLS:
        if col not in wide.columns:
            wide[col] = 0
    wide[STAT_COLS] = wide[STAT_COLS].fillna(0)

    meta = matches_df[["game_id", "home_team", "away_team", "competition", "date"]]
    wide = wide.merge(meta, on="game_id", how="left")

    def side(row):
        if row["team"] == row["home_team"]:
            return "home"
        if row["team"] == row["away_team"]:
            return "away"
        return "unmatched"

    wide["side"] = wide.apply(side, axis=1)
    unmatched = wide[wide["side"] == "unmatched"]
    if len(unmatched):
        print(f"  WARNING: {len(unmatched)} player-match rows have a team name that "
              f"doesn't match either side's home_team/away_team exactly "
              f"(team-name variant mismatch between the stats pull and the match "
              f"discovery pull) -- sample: {unmatched[['team','home_team','away_team']].drop_duplicates().head(10).to_dict('records')}")

    return wide


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Building matches table...")
    matches_df = build_matches()
    matches_path = os.path.join(OUT_DIR, "matches.csv")
    matches_df.to_csv(matches_path, index=False)
    print(f"Saved {len(matches_df)} matches -> {matches_path}\n")

    print("Building player-match wide table...")
    wide_df = build_player_match_wide(matches_df)
    wide_path = os.path.join(OUT_DIR, "player_match_wide.csv")
    wide_df.to_csv(wide_path, index=False)
    matched = (wide_df["side"] != "unmatched").sum()
    print(f"Saved {len(wide_df)} player-match rows ({matched} matched to a side) -> {wide_path}")


if __name__ == "__main__":
    main()
