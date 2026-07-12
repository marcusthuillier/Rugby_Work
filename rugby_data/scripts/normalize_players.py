"""
normalize_players.py
Section 4 of the rugby data collection spec: normalize player-level data to
  player_id, player_name, team, date, competition, stat_name, stat_value, source, retrieved_at
across sources, using canonical team names and ISO dates where available.

Produces:
  - rugby_data/processed/players_stats_normalized.csv  (per-match / per-season stat events)
  - rugby_data/processed/players_biographical.csv       (career-level bio data, not melted)
"""
import os
import sys
import datetime
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from _team_normalizer import build_normalizer, load_canon_teams  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RUGBY_DATA = os.path.join(ROOT, "rugby_data")
PROCESSED = os.path.join(RUGBY_DATA, "processed")
RETRIEVED_AT = datetime.date.today().isoformat()

CANON_TEAMS = load_canon_teams()
NORMALIZE = build_normalizer(CANON_TEAMS)


def map_team(raw):
    canonical, _ = NORMALIZE(raw)
    return canonical if canonical else raw  # keep raw name if unmapped, still useful for review


def iso_from_yyyymmdd(x):
    try:
        return datetime.datetime.strptime(str(int(x)), "%Y%m%d").strftime("%Y-%m-%d")
    except (ValueError, TypeError):
        return ""


def load_rugbypy_player_stats():
    path = os.path.join(RUGBY_DATA, "raw", "rugbypy", "player_stats_all.csv")
    if not os.path.exists(path):
        print("  [skip] rugbypy player_stats_all.csv not found (fetch not run/complete)")
        return pd.DataFrame()
    df = pd.read_csv(path)
    stat_cols = [
        "carries", "line_breaks", "tackles_completed", "turnovers_lost", "turnovers_won",
        "kicks", "passes", "metres_carried", "offloads", "defenders_beaten", "try_assists",
        "tries", "tackles_made", "tackles_missed", "dominant_tackles", "ruck_turnovers",
        "lineouts_won", "carries_per_minute", "total_tackles_per_minute", "red_cards",
        "yellow_cards", "penalties_conceded",
    ]
    stat_cols = [c for c in stat_cols if c in df.columns]
    df["_date_iso"] = df["game_date"].apply(iso_from_yyyymmdd)
    df["_team_c"] = df["team"].apply(map_team)

    id_cols = ["player_id", "player_name", "_team_c", "_date_iso", "competition"]
    melted = df.melt(id_vars=id_cols, value_vars=stat_cols, var_name="stat_name", value_name="stat_value")
    melted = melted.dropna(subset=["stat_value"])
    melted = melted.rename(columns={"_team_c": "team", "_date_iso": "date"})
    melted["source"] = "rugbypy (player_stats_all.csv)"
    melted["retrieved_at"] = RETRIEVED_AT
    print(f"  rugbypy player stats: {len(df)} player-match rows -> {len(melted)} stat events")
    return melted[["player_id", "player_name", "team", "date", "competition", "stat_name", "stat_value", "source", "retrieved_at"]]


def load_transientlunatic_events():
    path = os.path.join(PROCESSED, "transientlunatic_player_events.csv")
    if not os.path.exists(path):
        print("  [skip] transientlunatic_player_events.csv not found")
        return pd.DataFrame()
    df = pd.read_csv(path)
    df["team"] = df["team"].apply(map_team)
    out = df[["player_id", "player_name", "team", "date", "competition", "stat_name", "stat_value", "source", "retrieved_at"]].copy()
    print(f"  transientlunatic scoring events: {len(out)} rows")
    return out


def load_kaggle_its_rugby():
    path = os.path.join(RUGBY_DATA, "raw", "kaggle", "its-rugby-player-data", "itsrugby_players.csv")
    if not os.path.exists(path):
        print("  [skip] its-rugby-player-data not found")
        return pd.DataFrame()
    df = pd.read_csv(path)
    stat_cols = [c for c in ["pts", "played", "start", "try", "pen", "dp", "tr", "yellow", "red", "min"] if c in df.columns]
    df["team_c"] = df["team"].apply(map_team)
    # Only a season (year) is available, not an exact match date -- flagged via date_is_season_only.
    id_cols = ["player_id", "team_c", "year", "competition"]
    melted = df.melt(id_vars=id_cols, value_vars=stat_cols, var_name="stat_name", value_name="stat_value")
    melted = melted.dropna(subset=["stat_value"])
    melted = melted.rename(columns={"team_c": "team", "year": "date"})
    melted["player_name"] = ""  # source keys players by slug id only, no separate display name column
    melted["date_is_season_only"] = True
    melted["source"] = "kaggle/patricknaylor/its-rugby-player-data"
    melted["retrieved_at"] = RETRIEVED_AT
    print(f"  kaggle its-rugby-player-data: {len(df)} player-season rows -> {len(melted)} stat events")
    return melted[["player_id", "player_name", "team", "date", "competition", "stat_name", "stat_value",
                   "date_is_season_only", "source", "retrieved_at"]]


def main():
    print("Building players_stats_normalized.csv from:")
    frames = []
    for loader in [load_rugbypy_player_stats, load_transientlunatic_events, load_kaggle_its_rugby]:
        frames.append(loader())

    combined = pd.concat(frames, ignore_index=True, sort=False)
    out_path = os.path.join(PROCESSED, "players_stats_normalized.csv")
    combined.to_csv(out_path, index=False)
    print(f"\nSaved {out_path}: {len(combined)} total stat-event rows")

    # Biographical (career-level, not per-match) player data
    bio_path_src = os.path.join(RUGBY_DATA, "raw", "rugby-wanderers", "data", "1.main_data.csv")
    if os.path.exists(bio_path_src):
        bio = pd.read_csv(bio_path_src)
        bio["Team"] = bio["Team"].apply(map_team)
        bio["source"] = "github/hautahi/Rugby-Wanderers (1.main_data.csv)"
        bio["retrieved_at"] = RETRIEVED_AT
        bio_out = os.path.join(PROCESSED, "players_biographical.csv")
        bio.to_csv(bio_out, index=False)
        print(f"Saved {bio_out}: {len(bio)} player biography rows")
    else:
        print("  [skip] rugby-wanderers main_data.csv not found")


if __name__ == "__main__":
    main()
