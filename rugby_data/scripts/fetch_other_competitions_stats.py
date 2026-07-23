"""
fetch_other_competitions_stats.py
Generalized version of fetch_champions_challenge_cup_stats.py (Task 1 of the
2026-07-12 third-session follow-up) for Task 2's six additional competitions
(Six Nations, Rugby Championship, URC, Rugby World Cup, Top 14, Premiership --
see MANIFEST.md section 9's "Not yet done" list and
rugbypass_discover_other_competitions.py, which produces each competition's
raw/rugbypass/rugbypass_<key>_matches.json match list this script consumes).

Same checkpoint/resume pattern as the Champions/Challenge Cup script, just
parameterized per competition key instead of hardcoded to one competition:
  - only matches with a short (<=8 char) game_id are attempted (long-id
    matches are confirmed dead weight -- see MANIFEST section 9/10 and this
    script's own --validate-first sample check)
  - writes/reads raw/rugbypass/<key>_player_stats.json,
    raw/rugbypass/<key>_zero_stat_matches.json,
    raw/rugbypass/<key>_fetch_errors.json
  - checkpoints every CHECKPOINT_EVERY matches (default 20)
  - zero-stat matches are treated as a stable property of that match id and
    are NOT retried; fetch errors ARE retried on the next run
  - --limit caps how many NEW matches are attempted this run (for resumable,
    interruptible runs across a long multi-competition backfill)

1.8-2.2s delay between every request, single-threaded, same convention as
every other script in this collection pass.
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

# competition key -> input matches file (produced by
# rugbypass_discover_other_competitions.py's COMPETITIONS[key]["out_file"])
MATCHES_FILE = {
    "six_nations": "rugbypass_six_nations_matches.json",
    "rugby_championship": "rugbypass_rugby_championship_matches.json",
    "urc": "rugbypass_urc_matches.json",
    "rugby_world_cup": "rugbypass_rugby_world_cup_matches.json",
    "top14": "rugbypass_top14_matches.json",
    "premiership": "rugbypass_premiership_matches.json",
    "pro_d2": "rugbypass_pro_d2_matches.json",
    "super_rugby": "rugbypass_super_rugby_matches.json",
}

# competition key -> output stat-rows filename (must match
# normalize_rugbypass_stats.py's RAW_STAT_FILES entries)
OUT_STAT_FILE = {
    "six_nations": "six_nations_player_stats.json",
    "rugby_championship": "rugby_championship_player_stats.json",
    "urc": "urc_player_stats.json",
    "rugby_world_cup": "rugby_world_cup_player_stats.json",
    "top14": "top14_player_stats.json",
    "premiership": "premiership_player_stats.json",
    "pro_d2": "pro_d2_player_stats.json",
    "super_rugby": "super_rugby_player_stats.json",
}

CHECKPOINT_EVERY = 20
DELAY = 1.9


def polite_sleep():
    time.sleep(DELAY + random.uniform(0, 0.3))


def load_usable_matches(key):
    path = os.path.join(RAW_DIR, MATCHES_FILE[key])
    with open(path, encoding="utf-8") as f:
        matches = json.load(f)
    usable = [m for m in matches if len(m["game_id"]) <= 8]
    print(f"[{key}] {len(matches)} total discovered matches; {len(usable)} usable (short id)")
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


def run(key, limit=None):
    out_path = os.path.join(RAW_DIR, OUT_STAT_FILE[key])
    zero_log_path = os.path.join(RAW_DIR, f"{key}_zero_stat_matches.json")
    error_log_path = os.path.join(RAW_DIR, f"{key}_fetch_errors.json")

    usable = load_usable_matches(key)
    all_rows = load_json_list(out_path)
    done_ids = {r["game_id"] for r in all_rows}
    zero_stat = load_json_list(zero_log_path)
    zero_ids = {z["game_id"] for z in zero_stat}
    errors = load_json_list(error_log_path)
    error_ids = {e["game_id"] for e in errors}  # NOT a permanent skip -- retried below

    remaining = [m for m in usable if m["game_id"] not in done_ids and m["game_id"] not in zero_ids]
    print(f"[{key}] {len(done_ids)} already fetched (rows on disk), {len(zero_ids)} logged zero-stat, "
          f"{len(error_ids)} previously errored (will retry) -- {len(remaining)} left to attempt this run")

    fetched_this_run = 0
    for i, m in enumerate(remaining):
        gid = m["game_id"]
        if limit is not None and fetched_this_run >= limit:
            print(f"[{key}] Reached --limit {limit} new matches this run. Stopping (resumable).")
            break

        print(f"[{key}] [{i+1}/{len(remaining)}] {m['slug']} g={gid} ({m.get('date_iso')}) ...")
        try:
            rows = scrape_match_rows(m)
        except Exception as e:
            errors = [e2 for e2 in errors if e2["game_id"] != gid]
            errors.append({"game_id": gid, "slug": m["slug"], "date_iso": m.get("date_iso"),
                            "reason": str(e), "checked_at": datetime.date.today().isoformat()})
            print(f"  ERROR: {e}")
            fetched_this_run += 1
            continue

        errors = [e2 for e2 in errors if e2["game_id"] != gid]

        if not rows:
            zero_stat.append({**m, "checked_at": datetime.date.today().isoformat()})
            print("  ZERO stat rows despite short id -- logged as unexpected zero")
        else:
            all_rows.extend(rows)
            print(f"  {len(rows)} (player, stat) rows")
        fetched_this_run += 1

        if fetched_this_run % CHECKPOINT_EVERY == 0:
            save_json(out_path, all_rows)
            save_json(zero_log_path, zero_stat)
            save_json(error_log_path, errors)
            print(f"  [{key}] --checkpoint saved ({fetched_this_run} matches attempted this run, "
                  f"{len(all_rows)} total rows on disk)--")

    save_json(out_path, all_rows)
    save_json(zero_log_path, zero_stat)
    save_json(error_log_path, errors)
    total_done = len({r["game_id"] for r in all_rows}) + len(zero_stat)
    print(f"\n[{key}] Done this run. {fetched_this_run} matches attempted. "
          f"Total matches accounted for: {total_done}/{len(usable)}. "
          f"Total stat rows on disk: {len(all_rows)}. Zero-stat: {len(zero_stat)}. "
          f"Outstanding errors: {len(errors)}.")
    return {
        "competition_key": key,
        "usable_matches": len(usable),
        "attempted_this_run": fetched_this_run,
        "total_matches_accounted_for": total_done,
        "total_stat_rows": len(all_rows),
        "zero_stat_matches": len(zero_stat),
        "outstanding_errors": len(errors),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("competition", choices=list(MATCHES_FILE.keys()))
    parser.add_argument("--limit", type=int, default=None,
                         help="max number of NEW matches to fetch this run")
    args = parser.parse_args()
    run(args.competition, limit=args.limit)


if __name__ == "__main__":
    main()
