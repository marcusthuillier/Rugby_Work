"""
fetch_registries.py
Pulls the top-level registries from rugbypy (matches, teams, players,
competitions, venues) and saves each as CSV in raw/rugbypy/.
"""
import sys
import os
import traceback
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

OUT_DIR = os.path.dirname(__file__)

def save(df, name):
    if df is None:
        print(f"[FAIL] {name}: no data returned")
        return False
    path = os.path.join(OUT_DIR, f"{name}.csv")
    df.to_csv(path, index=False)
    print(f"[OK] {name}: {len(df)} rows -> {path}")
    return True

def main():
    from rugbypy.match import fetch_all_matches
    from rugbypy.team import fetch_all_teams
    from rugbypy.player import fetch_all_players
    from rugbypy.competition import fetch_all_competitions
    from rugbypy.venue import fetch_all_venues

    results = {}

    for name, fn in [
        ("match_registry", fetch_all_matches),
        ("team_registry", fetch_all_teams),
        ("player_registry", fetch_all_players),
        ("competition_registry", fetch_all_competitions),
        ("venue_registry", fetch_all_venues),
    ]:
        try:
            df = fn()
            results[name] = save(df, name)
        except Exception as e:
            print(f"[ERROR] {name}: {e}")
            traceback.print_exc()
            results[name] = False

    print("\nSummary:", results)

if __name__ == "__main__":
    main()
