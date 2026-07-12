"""
fetch_team_stats.py
Fetches fetch_team_stats(team_id) for every team in team_registry.csv and
concatenates into one CSV. Checkpoints progress so it can resume if
interrupted (skips team_ids already present in the output file).
"""
import os
import sys
import time
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from rugbypy.team import fetch_team_stats

HERE = os.path.dirname(__file__)
REGISTRY = os.path.join(HERE, "team_registry.csv")
OUT = os.path.join(HERE, "team_stats_all.csv")
FAILED_LOG = os.path.join(HERE, "team_stats_failed.csv")
DELAY = 0.3  # polite delay between requests (this hits raw.githubusercontent.com, a CDN, so lighter than a scraped site)

def main():
    teams = pd.read_csv(REGISTRY)

    done_ids = set()
    if os.path.exists(OUT):
        existing = pd.read_csv(OUT)
        done_ids = set(existing["team_id"].astype(str).unique())
        print(f"Resuming: {len(done_ids)} teams already fetched.")
    else:
        existing = None

    failed = []
    if os.path.exists(FAILED_LOG) and os.path.getsize(FAILED_LOG) > 0:
        try:
            failed = pd.read_csv(FAILED_LOG).to_dict("records")
        except pd.errors.EmptyDataError:
            failed = []

    frames = [existing] if existing is not None else []
    n = len(teams)
    for i, row in teams.iterrows():
        tid = str(row["team_id"])
        if tid in done_ids:
            continue
        try:
            stats = fetch_team_stats(tid)
            if stats is not None and len(stats) > 0:
                stats = stats.copy()
                stats["team_id"] = tid
                stats["team_name"] = row["team_name"]
                frames.append(stats)
                print(f"[{i+1}/{n}] OK team_id={tid} ({row['team_name']}): {len(stats)} rows")
            else:
                failed.append({"team_id": tid, "team_name": row["team_name"], "reason": "empty"})
                print(f"[{i+1}/{n}] EMPTY team_id={tid} ({row['team_name']})")
        except Exception as e:
            failed.append({"team_id": tid, "team_name": row["team_name"], "reason": str(e)})
            print(f"[{i+1}/{n}] ERROR team_id={tid} ({row['team_name']}): {e}")

        # checkpoint every 20 teams
        if (i + 1) % 20 == 0 and frames:
            pd.concat(frames, ignore_index=True).to_csv(OUT, index=False)
            pd.DataFrame(failed).to_csv(FAILED_LOG, index=False)
            print(f"  --checkpoint saved at {i+1}/{n}--")

        time.sleep(DELAY)

    if frames:
        pd.concat(frames, ignore_index=True).to_csv(OUT, index=False)
    pd.DataFrame(failed).to_csv(FAILED_LOG, index=False)
    print(f"\nDone. {len(frames)} team result-sets fetched this run. Failed: {len(failed)}")

if __name__ == "__main__":
    main()
