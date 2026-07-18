"""
rugbypass_discover_other_competitions.py
Task 2 of the 2026-07-12 third-session follow-up: extend the rugbypass match
discovery pipeline (rugbypass_match_discovery.py, MANIFEST.md section 9)
beyond Champions/Challenge Cup to Six Nations, Rugby Championship, URC, Rugby
World Cup, Top 14, and Gallagher Premiership (Pro D2 / Super Rugby lower
priority, added the same way later if time allows). Rugby Championship and
Rugby World Cup were added mid-pass by a 2026-07-12 coordinator scope update
(the original brief only listed the other four) -- priority order is now
Six Nations -> Rugby Championship -> URC -> Rugby World Cup -> Top 14 ->
Premiership, see PRIMARY_ORDER below.

Reuses discover_matches_for_candidates() / fetch_all_live_pairing_slugs() /
get_candidate_club_slugs_from_names() from rugbypass_match_discovery.py --
nothing here re-implements the network/parsing logic, it only supplies each
competition's candidate team-name list and the extra slug overrides that
list needs (on top of CLUB_SLUG_OVERRIDES, which already covers most
Champions Cup clubs and is reused as-is where a club plays in both).

Candidate team-name sources, per the brief:
  - six_nations        : hardcoded (only 6 national teams, no club-list-
    building needed)
  - rugby_championship : hardcoded (South Africa, New Zealand, Australia,
    Argentina -- 4 national teams)
  - urc                : processed/urc_players_biographical_2024_25.csv
    (SCORE Network pull, section 7 of MANIFEST.md) -- 16 canonical club names
  - rugby_world_cup    : NOT a separately-built list -- per the scope
    update's own instruction, reuses the same 10 national teams as
    six_nations + rugby_championship combined. RWC is a squad tournament
    across many editions rather than one ongoing league, so a pairing's
    head-to-head page mixes RWC matches together with regular Tests (and,
    for Six Nations teams, Six Nations matches) the same way Champions Cup
    pairings mixed in each pair's domestic-league meetings -- handled the
    same way, by filtering each meeting's own competition text to "Rugby
    World Cup" rather than trusting the candidate-pairing filter alone.
  - top14              : processed/transientlunatic_matches.csv,
    competition=="top14", most recent *complete* season (2024-2025 --
    2025-2026 is in progress and the transientlunatic file has a "TBC"
    placeholder team in it)
  - premiership        : same file, competition=="premiership", 2024-2025

All extra overrides below were individually confirmed against the live
sitemap token set (raw/rugbypass/sitemap_live_slugs.json) before being
hardcoded here -- see the development session's manual checks. Every
mapping is still re-verified at runtime by
get_candidate_club_slugs_from_names() regardless (defense in depth, and so
this file stays correct if the site ever renames a slug).

Each competition's id-format split (short id -> stats available vs long id
-> dead) is NOT assumed to match Champions Cup's 86%. Validate on a small
sample (a handful of discovered game ids, run through fetch_stat) before
committing to a full backfill for that competition -- see
validate_id_format_sample() below.
"""
import os
import sys
import json
import time
import random
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

import pandas as pd
from rugbypass_match_discovery import (
    fetch_all_live_pairing_slugs,
    get_candidate_club_slugs_from_names,
    discover_matches_for_candidates,
    RAW_DIR,
    PROCESSED_DIR,
)
from fetch_rugbypass_stats import fetch_stat, STAT_IDS

# --- per-competition candidate team-name lists + extra overrides ------------

SIX_NATIONS_TEAMS = ["England", "Ireland", "Wales", "France", "Scotland", "Italy"]
SIX_NATIONS_EXTRA_OVERRIDES = {}  # all 6 map via naive_slugify unchanged

# Added per 2026-07-12 coordinator scope update: Rugby Championship (Southern
# Hemisphere equivalent of Six Nations, added same priority tier) and Rugby
# World Cup (squad tournament, not a club competition -- candidate "teams"
# are just the same national teams, per the update's own instruction, not a
# separately-built list). Both confirmed to map via naive_slugify alone,
# offline against the cached sitemap token set, before any network call.
RUGBY_CHAMPIONSHIP_TEAMS = ["South Africa", "New Zealand", "Australia", "Argentina"]
RUGBY_CHAMPIONSHIP_EXTRA_OVERRIDES = {}  # all 4 map via naive_slugify unchanged

RUGBY_WORLD_CUP_TEAMS = SIX_NATIONS_TEAMS + RUGBY_CHAMPIONSHIP_TEAMS  # 10 nations
RUGBY_WORLD_CUP_EXTRA_OVERRIDES = {}

URC_EXTRA_OVERRIDES = {
    "cardiff": "cardiff-blues",
    "dragons": "gwent-dragons",
}


def _urc_teams():
    path = os.path.join(PROCESSED_DIR, "urc_players_biographical_2024_25.csv")
    df = pd.read_csv(path)
    return sorted(df["Team"].dropna().unique())


TOP14_EXTRA_OVERRIDES = {
    "bordeaux-begles": "bordeaux",
    "clermont auvergne": "clermont",
    "lyon o.u.": "lyon",
}

PREMIERSHIP_EXTRA_OVERRIDES = {
    "gloucester rugby": "gloucester",
    "newcastle falcons": "newcastle",
}

# Lower priority per the brief ("Pro D2 and Super Rugby, if time allows after
# 1-4") -- included here so the pipeline is ready to run, but NOT in
# PRIMARY_ORDER, so a bare `python rugbypass_discover_other_competitions.py`
# (no args) does not pick these up by accident.
PRO_D2_EXTRA_OVERRIDES = {
    "montauban": "us-montauban",
    "nevers": "uso-nevers",
    "provence": "provence-rugby",
}
SUPER_RUGBY_EXTRA_OVERRIDES = {
    "drua": "fijian-drua",
}


def _transientlunatic_teams(competition, season=None, exclude=("TBC",)):
    path = os.path.join(PROCESSED_DIR, "transientlunatic_matches.csv")
    df = pd.read_csv(path)
    sub = df[df["competition"] == competition]
    seasons = sorted(sub["season"].dropna().unique())
    if season is None:
        # most recent *complete* season -- second-to-last, since the last one
        # in this auto-updated file is typically still in progress (and, for
        # top14/premiership, contains a "TBC" placeholder team).
        season = seasons[-2]
    subl = sub[sub["season"] == season]
    teams = sorted(set(subl["home_team"]) | set(subl["away_team"]))
    teams = [t for t in teams if t not in exclude]
    return season, teams


COMPETITIONS = {
    "six_nations": {
        "names_fn": lambda: (None, SIX_NATIONS_TEAMS),
        "extra_overrides": SIX_NATIONS_EXTRA_OVERRIDES,
        "keywords": ("Six Nations",),
        "out_file": "rugbypass_six_nations_matches.json",
    },
    "rugby_championship": {
        "names_fn": lambda: (None, RUGBY_CHAMPIONSHIP_TEAMS),
        "extra_overrides": RUGBY_CHAMPIONSHIP_EXTRA_OVERRIDES,
        # "Tri Nations" was the same competition's name pre-2012 (before
        # Argentina joined) -- kept as a keyword the same way URC's entry
        # below also catches its Pro14/Pro12/Celtic League predecessor names,
        # so pre-2012 SANZAR matches between the 3 original members aren't
        # silently dropped just because Argentina's presence in the candidate
        # set implies the modern name.
        "keywords": ("Rugby Championship", "Tri Nations"),
        "out_file": "rugbypass_rugby_championship_matches.json",
    },
    "urc": {
        "names_fn": lambda: (None, _urc_teams()),
        "extra_overrides": URC_EXTRA_OVERRIDES,
        "keywords": ("United Rugby Championship", "Pro14", "PRO14", "Pro12", "Celtic League"),
        "out_file": "rugbypass_urc_matches.json",
    },
    "rugby_world_cup": {
        "names_fn": lambda: (None, RUGBY_WORLD_CUP_TEAMS),
        "extra_overrides": RUGBY_WORLD_CUP_EXTRA_OVERRIDES,
        "keywords": ("Rugby World Cup",),
        "out_file": "rugbypass_rugby_world_cup_matches.json",
    },
    "top14": {
        "names_fn": lambda: _transientlunatic_teams("top14"),
        "extra_overrides": TOP14_EXTRA_OVERRIDES,
        "keywords": ("Top 14", "TOP 14", "TOP14", "Top14"),
        "out_file": "rugbypass_top14_matches.json",
    },
    "premiership": {
        "names_fn": lambda: _transientlunatic_teams("premiership"),
        "extra_overrides": PREMIERSHIP_EXTRA_OVERRIDES,
        "keywords": ("Premiership",),
        "out_file": "rugbypass_premiership_matches.json",
    },
    "pro_d2": {
        "names_fn": lambda: _transientlunatic_teams("pro-d2"),
        "extra_overrides": PRO_D2_EXTRA_OVERRIDES,
        "keywords": ("Pro D2", "PRO D2", "ProD2"),
        "out_file": "rugbypass_pro_d2_matches.json",
    },
    "super_rugby": {
        "names_fn": lambda: _transientlunatic_teams("super-rugby"),
        "extra_overrides": SUPER_RUGBY_EXTRA_OVERRIDES,
        "keywords": ("Super Rugby",),
        "out_file": "rugbypass_super_rugby_matches.json",
    },
}

# Default set run by `main()` with no CLI args -- the brief's priority order,
# updated 2026-07-12 by coordinator scope update: Six Nations -> Rugby
# Championship -> URC -> Rugby World Cup -> Top 14 -> Premiership.
# pro_d2/super_rugby are reachable explicitly (e.g. `python
# rugbypass_discover_other_competitions.py pro_d2 super_rugby`) but are not
# picked up by a bare invocation.
PRIMARY_ORDER = ["six_nations", "rugby_championship", "urc", "rugby_world_cup", "top14", "premiership"]


def discover_competition(key):
    cfg = COMPETITIONS[key]
    season, names = cfg["names_fn"]()
    all_slugs = fetch_all_live_pairing_slugs()
    slug_map, unmapped = get_candidate_club_slugs_from_names(
        names, extra_overrides=cfg["extra_overrides"], all_slugs=all_slugs
    )
    print(f"[{key}] season={season} candidate teams={len(names)} "
          f"mapped={len(slug_map)} unmapped={len(unmapped)} {unmapped}")
    candidate_club_slugs = set(slug_map.values())
    matches, candidate_pairs = discover_matches_for_candidates(
        candidate_club_slugs, cfg["keywords"], all_slugs
    )

    out_path = os.path.join(RAW_DIR, cfg["out_file"])
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(matches, f, indent=2)
    print(f"[{key}] saved {len(matches)} matches -> {out_path}")

    by_comp = {}
    for m in matches:
        by_comp[m["competition"]] = by_comp.get(m["competition"], 0) + 1
    print(f"[{key}] by competition: {by_comp}")
    id_lens = {}
    for m in matches:
        id_lens[len(m["game_id"])] = id_lens.get(len(m["game_id"]), 0) + 1
    print(f"[{key}] game_id length distribution: {id_lens}")

    return {
        "competition_key": key,
        "season_used_for_candidates": season,
        "candidate_teams": len(names),
        "unmapped_teams": unmapped,
        "candidate_pairings_checked": len(candidate_pairs),
        "matches_discovered": len(matches),
        "by_competition_label": by_comp,
        "game_id_length_distribution": id_lens,
    }


# --- sample validation: does the short/long id split hold for this comp? ---

DELAY = 1.9


def polite_sleep():
    time.sleep(DELAY + random.uniform(0, 0.3))


def validate_id_format_sample(key, n_short=2, n_long=2):
    """Pull one stat category (completed_tackles -- cheap, always present in
    STAT_IDS) for a small sample of short-id and long-id matches (if any of
    each exist) to confirm short ids return real rows and long ids don't,
    the same check done for Champions Cup in MANIFEST.md section 9. Returns
    a small report dict; does NOT commit to a full backfill by itself."""
    cfg = COMPETITIONS[key]
    path = os.path.join(RAW_DIR, cfg["out_file"])
    with open(path, encoding="utf-8") as f:
        matches = json.load(f)
    short = [m for m in matches if len(m["game_id"]) <= 8]
    long_ = [m for m in matches if len(m["game_id"]) > 8]

    def sample_check(sample):
        results = []
        for m in sample:
            polite_sleep()
            try:
                rows = fetch_stat(m["slug"], m["game_id"], "completed_tackles")
            except Exception as e:
                results.append({"game_id": m["game_id"], "slug": m["slug"], "error": str(e)})
                continue
            results.append({"game_id": m["game_id"], "slug": m["slug"], "rows": len(rows)})
        return results

    short_sample = short[:n_short]
    long_sample = long_[:n_long]
    report = {
        "competition_key": key,
        "total_matches": len(matches),
        "short_id_count": len(short),
        "long_id_count": len(long_),
        "short_sample_result": sample_check(short_sample),
        "long_sample_result": sample_check(long_sample),
    }
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("competitions", nargs="*", default=PRIMARY_ORDER,
                         help="subset of: " + ", ".join(COMPETITIONS.keys()) +
                              f" (default: {PRIMARY_ORDER})")
    parser.add_argument("--validate", action="store_true",
                         help="also run a small id-format validation sample after discovery")
    args = parser.parse_args()

    summary = {}
    for key in args.competitions:
        print(f"\n=== Discovering: {key} ===")
        summary[key] = discover_competition(key)
        if args.validate:
            summary[key]["validation"] = validate_id_format_sample(key)

    summary_path = os.path.join(RAW_DIR, "other_competitions_discovery_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved discovery summary -> {summary_path}")


if __name__ == "__main__":
    main()
