"""
fetch_player_stats.py
Fetches fetch_player_stats(player_id) for players in player_registry.csv and
concatenates into one CSV. Checkpoints every N players so it can resume if
interrupted. Given the volume (thousands of players), this is designed to be
run for a bounded time budget and resumed later -- it always picks up where
it left off by skipping player_ids already present in the output file.
"""
import os
import sys
import time
import argparse
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from rugbypy.player import fetch_player_stats

HERE = os.path.dirname(__file__)
REGISTRY = os.path.join(HERE, "player_registry.csv")
OUT = os.path.join(HERE, "player_stats_all.csv")
FAILED_LOG = os.path.join(HERE, "player_stats_failed.csv")
DELAY = 0.15

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="max number of NEW players to fetch this run")
    parser.add_argument("--checkpoint-every", type=int, default=50)
    args = parser.parse_args()

    players = pd.read_csv(REGISTRY)

    done_ids = set()
    if os.path.exists(OUT):
        existing = pd.read_csv(OUT)
        done_ids = set(existing["player_id"].astype(str).unique())
        print(f"Resuming: {len(done_ids)} players already fetched.")
    else:
        existing = None

    failed_ids = set()
    failed = []
    if os.path.exists(FAILED_LOG) and os.path.getsize(FAILED_LOG) > 0:
        try:
            failed = pd.read_csv(FAILED_LOG).to_dict("records")
            failed_ids = {str(f["player_id"]) for f in failed}
        except pd.errors.EmptyDataError:
            failed = []

    frames = [existing] if existing is not None else []
    n = len(players)
    fetched_this_run = 0

    for i, row in players.iterrows():
        pid = str(row["player_id"])
        if pid in done_ids or pid in failed_ids:
            continue
        if args.limit is not None and fetched_this_run >= args.limit:
            print(f"Reached --limit {args.limit} new players this run. Stopping (resumable).")
            break
        try:
            stats = fetch_player_stats(pid)
            if stats is not None and len(stats) > 0:
                stats = stats.copy()
                stats["player_id"] = pid
                stats["player_name"] = row["player_name"]
                frames.append(stats)
                print(f"[{i+1}/{n}] OK player_id={pid} ({row['player_name']}): {len(stats)} rows")
            else:
                failed.append({"player_id": pid, "player_name": row["player_name"], "reason": "empty"})
                print(f"[{i+1}/{n}] EMPTY player_id={pid} ({row['player_name']})")
        except Exception as e:
            failed.append({"player_id": pid, "player_name": row["player_name"], "reason": str(e)})
            print(f"[{i+1}/{n}] ERROR player_id={pid} ({row['player_name']}): {e}")

        fetched_this_run += 1

        if fetched_this_run % args.checkpoint_every == 0 and frames:
            pd.concat(frames, ignore_index=True).to_csv(OUT, index=False)
            pd.DataFrame(failed).to_csv(FAILED_LOG, index=False)
            print(f"  --checkpoint saved ({fetched_this_run} fetched this run)--")

        time.sleep(DELAY)

    if frames:
        pd.concat(frames, ignore_index=True).to_csv(OUT, index=False)
    pd.DataFrame(failed).to_csv(FAILED_LOG, index=False)
    print(f"\nDone this run. {fetched_this_run} new players attempted. "
          f"Total done={len(done_ids) + fetched_this_run - len(failed)} approx, failed_total={len(failed)}")

if __name__ == "__main__":
    main()
