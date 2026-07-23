"""
fetch_champions_challenge_cup_stats.py
Task 1 of the 2026-07-12 third-session follow-up (see MANIFEST.md section 9's
"Not yet done" list): full backfill of per-player match stats for all
"usable" (short-game-id) Champions Cup / Challenge Cup matches discovered by
rugbypass_match_discovery.py.

Of the 330 matches in raw/rugbypass/rugbypass_champions_cup_matches.json,
285 have a short (5-6 digit) game id -- confirmed to have real per-player
stats behind them -- and 45 have a long (14-digit, date-encoded) game id --
confirmed to return zero rows for every stat category, a dead end. This
script fetches only the 285 usable matches, skipping the 45 long-id ones
entirely (no re-verification -- already confirmed dead in the prior pass).

Reuses fetch_stat()/STAT_IDS from fetch_rugbypass_stats.py (the proven
per-player-stats POST call) rather than reimplementing it.

Checkpointing / resumability (same pattern as
raw/rugbypy/fetch_player_stats.py): writes accumulated rows to
raw/rugbypass/champions_challenge_cup_player_stats.json every
CHECKPOINT_EVERY matches. On restart, already-fetched game_ids are read
back out of that file (plus the zero-stat and error logs) and skipped, so
an interrupted run picks up exactly where it left off. Three possible
outcomes per match, each logged distinctly instead of being conflated:
  1. success -> rows appended to the main output file
  2. short id but genuinely zero stat rows returned (unexpected) ->
     logged to champions_challenge_cup_zero_stat_matches.json
  3. a request errored (network/HTTP) -> logged to
     champions_challenge_cup_fetch_errors.json (not retried automatically
     within the same run -- rerun the script to retry these, since they're
     excluded from "already done" only implicitly by staying out of the
     other two logs -- see NOTE below)

NOTE on retrying errors: fetch errors ARE retried on the next run (they are
not added to a permanent skip-set), unlike zero-stat matches, which are
assumed to be a stable characteristic of that match's id (not a transient
condition) and are not retried.

1.8-2.2s delay between every request (same convention as
fetch_rugbypass_stats.py / rugbypass_match_discovery.py), single-threaded.
"""
import os
import sys
import json
import time
import random
import datetime
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from fetch_rugbypass_stats import fetch_stat, EXTENDED_STAT_IDS as STAT_IDS  # reuse proven call

RAW_DIR = os.path.join(ROOT, "rugby_data", "raw", "rugbypass")
MATCHES_PATH = os.path.join(RAW_DIR, "rugbypass_champions_cup_matches.json")
OUT_PATH = os.path.join(RAW_DIR, "champions_challenge_cup_player_stats.json")
ZERO_LOG_PATH = os.path.join(RAW_DIR, "champions_challenge_cup_zero_stat_matches.json")
ERROR_LOG_PATH = os.path.join(RAW_DIR, "champions_challenge_cup_fetch_errors.json")

CHECKPOINT_EVERY = 20
DELAY = 1.9


def polite_sleep():
    time.sleep(DELAY + random.uniform(0, 0.3))


def load_usable_matches():
    with open(MATCHES_PATH, encoding="utf-8") as f:
        matches = json.load(f)
    usable = [m for m in matches if len(m["game_id"]) <= 8]
    print(f"{len(matches)} total discovered matches; {len(usable)} usable (short id)")
    return usable


def load_json_list(path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return []


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def scrape_match_rows(m):
    rows = []
    for stat in STAT_IDS:
        polite_sleep()
        r = fetch_stat(m["slug"], m["game_id"], stat)  # let exceptions propagate
        rows.extend(r)
    today = datetime.date.today().isoformat()
    for row in rows:
        row["match_slug"] = m["slug"]
        row["game_id"] = m["game_id"]
        row["competition"] = m["competition"]
        row["date_iso"] = m.get("date_iso")
        row["home_team"] = m.get("home_team")
        row["away_team"] = m.get("away_team")
        row["source"] = "rugbypass.com (match-centre players-stats AJAX)"
        row["retrieved_at"] = today
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None,
                         help="max number of NEW matches to fetch this run")
    args = parser.parse_args()

    usable = load_usable_matches()
    all_rows = load_json_list(OUT_PATH)
    done_ids = {r["game_id"] for r in all_rows}
    zero_stat = load_json_list(ZERO_LOG_PATH)
    zero_ids = {z["game_id"] for z in zero_stat}
    errors = load_json_list(ERROR_LOG_PATH)
    error_ids = {e["game_id"] for e in errors}  # NOT a permanent skip -- retried below

    remaining = [m for m in usable if m["game_id"] not in done_ids and m["game_id"] not in zero_ids]
    print(f"{len(done_ids)} already fetched (rows on disk), {len(zero_ids)} logged zero-stat, "
          f"{len(error_ids)} previously errored (will retry) -- {len(remaining)} left to attempt this run")

    fetched_this_run = 0
    for i, m in enumerate(remaining):
        gid = m["game_id"]
        if args.limit is not None and fetched_this_run >= args.limit:
            print(f"Reached --limit {args.limit} new matches this run. Stopping (resumable).")
            break

        print(f"[{i+1}/{len(remaining)}] {m['slug']} g={gid} ({m.get('date_iso')}) ...")
        try:
            rows = scrape_match_rows(m)
        except Exception as e:
            # drop any stale error entry for this id, log fresh
            errors = [e2 for e2 in errors if e2["game_id"] != gid]
            errors.append({"game_id": gid, "slug": m["slug"], "date_iso": m.get("date_iso"),
                            "reason": str(e), "checked_at": datetime.date.today().isoformat()})
            print(f"  ERROR: {e}")
            fetched_this_run += 1
            continue

        # success this run -- clear any stale error entry for this id
        errors = [e2 for e2 in errors if e2["game_id"] != gid]

        if not rows:
            zero_stat.append({**m, "checked_at": datetime.date.today().isoformat()})
            print("  ZERO stat rows despite short id -- logged as unexpected zero")
        else:
            all_rows.extend(rows)
            print(f"  {len(rows)} (player, stat) rows")
        fetched_this_run += 1

        if fetched_this_run % CHECKPOINT_EVERY == 0:
            save_json(OUT_PATH, all_rows)
            save_json(ZERO_LOG_PATH, zero_stat)
            save_json(ERROR_LOG_PATH, errors)
            print(f"  --checkpoint saved ({fetched_this_run} matches attempted this run, "
                  f"{len(all_rows)} total rows on disk)--")

    save_json(OUT_PATH, all_rows)
    save_json(ZERO_LOG_PATH, zero_stat)
    save_json(ERROR_LOG_PATH, errors)
    total_done = len({r["game_id"] for r in all_rows}) + len(zero_stat)
    print(f"\nDone this run. {fetched_this_run} matches attempted. "
          f"Total matches accounted for: {total_done}/{len(usable)}. "
          f"Total stat rows on disk: {len(all_rows)}. Zero-stat: {len(zero_stat)}. "
          f"Outstanding errors: {len(errors)}.")


if __name__ == "__main__":
    main()
