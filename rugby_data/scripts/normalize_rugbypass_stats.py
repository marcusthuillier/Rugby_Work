"""
normalize_rugbypass_stats.py
Normalizes the raw per-player match-stat pulls from rugbypass.com (Task 1 of
the 2026-07-12 third-session follow-up, see MANIFEST.md) into
processed/rugbypass_player_match_stats.csv.

Input: raw/rugbypass/champions_challenge_cup_player_stats.json (a flat list
of {player_name, team, stat_name, stat_value, match_slug, game_id,
competition, date_iso, home_team, away_team, source, retrieved_at} dicts --
see fetch_champions_challenge_cup_stats.py). Later competitions (Six
Nations, Rugby Championship, URC, Rugby World Cup, Top 14, Premiership --
Task 2, scope expanded 2026-07-12 to add Rugby Championship/Rugby World Cup)
append their own raw JSON files in the same shape and are concatenated in
here too, each still carrying its own `competition` value so provenance
stays intact.

Output columns: player_name, team, stat_name, stat_value, match_slug,
game_id, competition, date, source, retrieved_at. Deliberately no
player_id column -- rugbypass's player-stats widget returns display names
only, no stable per-player identifier, unlike rugbypy's player_registry.csv
id space. Rather than fabricate one (e.g. hashing team+name, which would
silently collide across seasons/transfers or across two same-named
players), this is explicitly name-keyed only, matching the brief's
instruction not to fabricate a player_id.
"""
import os
import glob
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RAW_DIR = os.path.join(ROOT, "rugby_data", "raw", "rugbypass")
PROCESSED_DIR = os.path.join(ROOT, "rugby_data", "processed")

# Raw stat-pull files to combine, in the order they were produced. Each new
# competition backfill (Task 2) should append its output filename here.
RAW_STAT_FILES = [
    "champions_challenge_cup_player_stats.json",
    "six_nations_player_stats.json",
    "rugby_championship_player_stats.json",
    "urc_player_stats.json",
    "rugby_world_cup_player_stats.json",
    "top14_player_stats.json",
    "premiership_player_stats.json",
    "super_rugby_player_stats.json",
]

OUT_COLUMNS = [
    "player_name", "team", "stat_name", "stat_value",
    "match_slug", "game_id", "competition", "date", "source", "retrieved_at",
]


def load_raw(filename):
    path = os.path.join(RAW_DIR, filename)
    if not os.path.exists(path):
        return None
    df = pd.read_json(path)
    if df.empty:
        return None
    return df


def main():
    frames = []
    for fname in RAW_STAT_FILES:
        df = load_raw(fname)
        if df is None:
            print(f"  (skip) {fname}: not found or empty")
            continue
        df = df.rename(columns={"date_iso": "date"})
        missing = [c for c in OUT_COLUMNS if c not in df.columns]
        for c in missing:
            df[c] = None
        frames.append(df[OUT_COLUMNS])
        print(f"  loaded {fname}: {len(df)} rows")

    if not frames:
        print("No raw rugbypass stat files found -- nothing to normalize.")
        return

    combined = pd.concat(frames, ignore_index=True)
    before = len(combined)
    combined = combined.drop_duplicates(
        subset=["player_name", "team", "stat_name", "match_slug", "game_id"]
    )
    after = len(combined)
    if before != after:
        print(f"Dropped {before - after} exact-duplicate rows (same player/stat/match "
              f"appearing in more than one raw source file)")

    out_path = os.path.join(PROCESSED_DIR, "rugbypass_player_match_stats.csv")
    combined.to_csv(out_path, index=False)
    print(f"\nSaved {len(combined)} rows -> {out_path}")

    print("\nBy competition:")
    print(combined["competition"].value_counts())
    print(f"\nUnique matches: {combined['game_id'].nunique()}")
    print(f"Unique players (name-keyed, not a stable id): {combined['player_name'].nunique()}")


if __name__ == "__main__":
    main()
