"""
normalize_score_network.py
Normalizes the SCORE Network URC player profiles CSV
(raw/score_network/rugby_player_profiles_2024-25.csv, 723 rows) into
processed/urc_players_biographical_2024_25.csv.

Columns follow the style of the existing players_biographical.csv
(Name, Team, Position, source, retrieved_at overlap directly; Age,
Birthdate, Height_m, Weight_kg are new fields this source adds that
players_biographical.csv doesn't have, so they're kept as extra columns
rather than dropped).

Team names are conformed to the canonical fixtures.csv team set using the
same normalizer (_team_normalizer.py / team_name_map.csv approach) as every
other source. Any raw club name that doesn't resolve is logged to
processed/score_network_unmapped_teams.csv rather than guessed (per spec).
"""
import os
import sys
import datetime
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from _team_normalizer import build_normalizer, load_canon_teams  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RUGBY_DATA = os.path.join(ROOT, "rugby_data")
RAW_PATH = os.path.join(RUGBY_DATA, "raw", "score_network", "rugby_player_profiles_2024-25.csv")
PROCESSED = os.path.join(RUGBY_DATA, "processed")
RETRIEVED_AT = datetime.date.today().isoformat()
SOURCE = "data.scorenetwork.org (rugby_player_profiles_2024-25.csv)"


def main():
    canon_teams = load_canon_teams()
    normalize = build_normalizer(canon_teams)

    df = pd.read_csv(RAW_PATH)
    print(f"Loaded {len(df)} rows from {RAW_PATH}")

    mapped, match_types = [], []
    unmapped_rows = []
    for raw_team in df["Team"]:
        canonical, match_type = normalize(raw_team)
        if canonical is None:
            unmapped_rows.append({"raw_name": raw_team, "source": SOURCE})
            mapped.append(raw_team)  # keep raw name, flagged separately
        else:
            mapped.append(canonical)
        match_types.append(match_type)

    out = pd.DataFrame({
        "Name": df["Name"],
        "Team": mapped,
        "Team_raw": df["Team"],
        "Team_match_type": match_types,
        "Position": df["Position"],
        "Age": df["Age"],
        "Birthdate": df["Birthdate"],
        "Height_m": df["Height"],
        "Weight_kg": df["Weight"],
        "source": SOURCE,
        "retrieved_at": RETRIEVED_AT,
    })

    os.makedirs(PROCESSED, exist_ok=True)
    out_path = os.path.join(PROCESSED, "urc_players_biographical_2024_25.csv")
    out.to_csv(out_path, index=False)
    print(f"Saved {out_path}: {len(out)} rows")

    unmapped_df = pd.DataFrame(unmapped_rows).drop_duplicates()
    unmapped_path = os.path.join(PROCESSED, "score_network_unmapped_teams.csv")
    unmapped_df.to_csv(unmapped_path, index=False)
    print(f"Saved {unmapped_path}: {len(unmapped_df)} unmapped raw team names "
          f"(out of {df['Team'].nunique()} unique teams in source)")
    print("\nTeam mapping summary:")
    print(pd.Series(match_types).value_counts())


if __name__ == "__main__":
    main()
