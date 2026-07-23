"""
backfill_extended_stats.py
Retroactively adds the 4 stat categories found on 2026-07-19 (points,
penalties_conceded, lineouts_won, yellow_cards -- see the EXTENDED_STAT_IDS
comment in fetch_rugbypass_stats.py for how these were found and verified)
to every match already collected before that discovery, across all
competitions. Doesn't re-fetch the original 13 stats -- only pulls the 4 new
ones and merges them into each competition's existing raw player_stats.json.

Checkpointed/resumable the same way as fetch_champions_challenge_cup_stats.py
and fetch_other_competitions_stats.py: re-running skips (match, stat) pairs
already present in the output file.

Usage:
    python backfill_extended_stats.py <competition_key> [<competition_key> ...]
    python backfill_extended_stats.py --all
"""
import os
import sys
import json
import time
import random
import argparse
import datetime
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from fetch_rugbypass_stats import fetch_stat  # reuse proven call

RAW_DIR = os.path.join(ROOT, "rugby_data", "raw", "rugbypass")

NEW_STAT_IDS = ["points", "penalties_conceded", "lineouts_won", "yellow_cards"]

# competition key -> (existing player-stats file, existing matches file)
COMPETITIONS = {
    "champions_challenge_cup": ("champions_challenge_cup_player_stats.json", "rugbypass_champions_cup_matches.json"),
    "six_nations": ("six_nations_player_stats.json", "rugbypass_six_nations_matches.json"),
    "rugby_championship": ("rugby_championship_player_stats.json", "rugbypass_rugby_championship_matches.json"),
    "urc": ("urc_player_stats.json", "rugbypass_urc_matches.json"),
    "rugby_world_cup": ("rugby_world_cup_player_stats.json", "rugbypass_rugby_world_cup_matches.json"),
    "top14": ("top14_player_stats.json", "rugbypass_top14_matches.json"),
    "premiership": ("premiership_player_stats.json", "rugbypass_premiership_matches.json"),
    "super_rugby": ("super_rugby_player_stats.json", "rugbypass_super_rugby_matches.json"),
}

CHECKPOINT_EVERY = 20
DELAY = 1.8


def polite_sleep():
    time.sleep(DELAY + random.uniform(0, 0.4))


def load_json(path, default):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return default


def save_json_atomic(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def backfill_competition(key):
    stats_file, matches_file = COMPETITIONS[key]
    stats_path = os.path.join(RAW_DIR, stats_file)
    matches_path = os.path.join(RAW_DIR, matches_file)

    if not os.path.exists(stats_path):
        print(f"[{key}] SKIP -- {stats_file} not found (not collected yet)")
        return
    if not os.path.exists(matches_path):
        print(f"[{key}] SKIP -- {matches_file} not found")
        return

    existing_rows = load_json(stats_path, [])
    matches = load_json(matches_path, [])

    # Slug per game_id -- prefer the existing stats rows (already proven to
    # resolve), fall back to the matches file.
    slug_by_gid = {}
    for r in existing_rows:
        slug_by_gid.setdefault(r["game_id"], r.get("match_slug"))
    for m in matches:
        gid = str(m["game_id"])
        slug_by_gid.setdefault(gid, m.get("slug"))

    # A match "has extended stats already" if any row for it uses a new stat_name.
    game_ids_with_data = {r["game_id"] for r in existing_rows}
    game_ids_with_new_stats = {r["game_id"] for r in existing_rows if r["stat_name"] in NEW_STAT_IDS}
    game_ids_confirmed_zero = {r["game_id"] for r in existing_rows} - {
        r["game_id"] for r in existing_rows if r.get("stat_value") is not None
    }
    # A match with genuinely zero stats overall (the "long id"/no-data matches
    # from earlier passes) won't have ANY rows in existing_rows for the
    # original 13 stats either -- those game_ids simply won't appear in
    # slug_by_gid derived from existing_rows, but will still appear via the
    # matches file fallback. Skip attempting new stats for those; if the
    # widget had nothing for the original 13, it won't have these either
    # (same underlying match record).
    zero_stat_gids = set(slug_by_gid) - game_ids_with_data

    to_process = [gid for gid in slug_by_gid if gid not in game_ids_with_new_stats and gid not in zero_stat_gids]
    print(f"[{key}] {len(slug_by_gid)} known matches; {len(game_ids_with_new_stats)} already have extended stats; "
          f"{len(zero_stat_gids)} previously confirmed zero-stat (skipped); {len(to_process)} to attempt this run")

    errors_path = os.path.join(RAW_DIR, f"{key}_extended_stats_fetch_errors.json")
    errors = load_json(errors_path, [])
    error_gids = {e["game_id"] for e in errors}
    # retry previously-errored ones this run too
    to_process = list(dict.fromkeys(to_process + [gid for gid in error_gids if gid in slug_by_gid]))
    errors = [e for e in errors if e["game_id"] not in to_process]  # will be re-added if they fail again

    new_rows = []
    attempted = 0
    for i, gid in enumerate(to_process):
        slug = slug_by_gid[gid]
        print(f"[{key}] [{i+1}/{len(to_process)}] {slug} g={gid} ...")
        row_count_this_match = 0
        had_error = False
        for stat in NEW_STAT_IDS:
            polite_sleep()
            try:
                rows = fetch_stat(slug, gid, stat)
            except Exception as e:
                print(f"    stat={stat}: ERROR {e}")
                errors.append({"game_id": gid, "slug": slug, "stat": stat, "reason": str(e),
                                "checked_at": datetime.date.today().isoformat()})
                had_error = True
                continue
            for r in rows:
                r["match_slug"] = slug
                r["game_id"] = gid
                r["competition"] = next((m["competition"] for m in matches if str(m["game_id"]) == gid), None)
                r["source"] = "rugbypass.com (match-centre players-stats AJAX)"
                r["retrieved_at"] = datetime.date.today().isoformat()
            new_rows.extend(rows)
            row_count_this_match += len(rows)
        print(f"    -> {row_count_this_match} new (player, stat) rows" + (" [had errors]" if had_error else ""))
        attempted += 1

        if attempted % CHECKPOINT_EVERY == 0:
            save_json_atomic(existing_rows + new_rows, stats_path)
            save_json_atomic(errors, errors_path)
            print(f"  [{key}] --checkpoint saved ({attempted} matches attempted this run, "
                  f"{len(existing_rows) + len(new_rows)} total rows on disk)--")

    save_json_atomic(existing_rows + new_rows, stats_path)
    save_json_atomic(errors, errors_path)
    print(f"[{key}] Done. {attempted} matches attempted, {len(new_rows)} new rows added. "
          f"Total rows now {len(existing_rows) + len(new_rows)}. Outstanding errors: {len(errors)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("competitions", nargs="*")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    keys = list(COMPETITIONS.keys()) if args.all else args.competitions
    if not keys:
        parser.error("pass competition keys or --all")

    for key in keys:
        if key not in COMPETITIONS:
            print(f"Unknown competition key: {key} (choices: {list(COMPETITIONS.keys())})")
            continue
        backfill_competition(key)


if __name__ == "__main__":
    main()
