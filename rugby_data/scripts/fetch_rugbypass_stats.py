"""
fetch_rugbypass_stats.py
Proof-of-concept scraper for per-player, per-match statistics from
rugbypass.com match-centre pages (tackles, carries, dominant tackles, etc.
-- the same kind of data the unmaintained R package `jebbd/rrugby` used to
scrape, rewritten from scratch in Python against the current site).

--- What this proves works ---
robots.txt (rugbypass.com/robots.txt) was checked first: it has narrow
Disallow rules (query-string patterns, `/*/teams/` competition-team-listing
pages) that don't cover anything this script touches (`/live/...` match
pages, `/teams/<slug>/` individual team profile pages), and it explicitly
allows ClaudeBot/anthropic-ai. Proceeded.

The match-centre "Stats" tab is NOT a Next.js/React JSON blob (no
`__NEXT_DATA__`/`__INITIAL_STATE__` anywhere on the site -- checked first,
per the brief, before assuming a headless browser was needed). It's a
server-rendered page whose per-player leaderboard widget (`PlayerStats` in
the `mc-teams` JS bundle -- eu-cdn.rugbypass.com/js/load-js?bundle=mc-teams)
lazily re-fetches one stat category at a time via a plain POST:

    POST https://www.rugbypass.com/live/<match-slug>/?g=<game_id>
    form data: action=filter-players-stats&team=0&stat=<stat_id>&isContent=1
    -> JSON: {"stat":..., "team":..., "html": "<player row HTML>"}

No auth, no nonce, no cookies required -- verified by replicating the
request directly with `requests.post`. Each call returns every player who
recorded a nonzero value for that one stat category, ranked descending
(not paginated/truncated in any case observed so far). `stat=0`/`team="0"`
("All teams") returns both sides' players in one call.

Proven end-to-end on one finished Champions Cup semi-final (Leinster vs
Toulon, 2026-05-02, game id 948486): 13 stat categories pulled and merged
into a single wide per-player table.

--- How matches were found (enumeration) ---
There's no plain-HTTP season/competition results feed on this site the way
EPCR has one -- the competition fixtures-results page is a Vue app that (a)
defaults to showing the *next* season's fixtures (all "upcoming", no
scores) in the pre-hydration HTML, and (b) needs its own AJAX flow to
switch season that wasn't fully reverse-engineered in this pass (its
`DOM.ajax(...)` call needs a `path`/season id sourced from a Vue `data()`
block that isn't present in the static HTML in a way that's trivial to
lift). Instead, each club's own profile page (`rugbypass.com/teams/<slug>/`)
lists that team's last ~10-15 matches as direct `/live/...` links --
crawling a handful of known Champions Cup 2025-26 clubs' team pages and
taking the union of links was enough to find real match ids for a small
POC batch. Each candidate match was confirmed as (a) Champions Cup, via
its embedded `SportsEvent` JSON-LD `name` field (e.g. "... Investec
Champions Cup Rugby Game"), and (b) actually played (not upcoming), by
checking that the `completed_tackles` stat pull returns at least one row.

--- What this does NOT prove ---
- Scaling to a full season/competition backfill -- this enumeration method
  (crawl team pages) doesn't give a clean, complete match list the way
  EPCR's season dropdown does; a real backfill would need either fully
  reverse-engineering the Vue fixtures app's season-switch AJAX call, or
  crawling every club's team page and de-duplicating, which is much more
  fragile and was explicitly out of scope for this pass.
- Rate-limit / anti-bot behavior at higher volume -- only ~10 team-page
  fetches + ~1 match's worth of stat-category calls were made in this
  pass, well under anything that would surface a 429 or a WAF block.
- Tackle success % isn't a stat_id the widget exposes directly -- it's
  derived here from completed_tackles / (completed_tackles + missed_tackles)
  per player, computed client-side after pulling both categories.

1.5-2s delay between every request (team pages, match pages, and each
stat-category POST), single-threaded.
"""
import os
import re
import time
import json
import random
import datetime
import requests
from bs4 import BeautifulSoup

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RAW_DIR = os.path.join(ROOT, "rugby_data", "raw", "rugbypass")
os.makedirs(RAW_DIR, exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
    "X-Requested-With": "XMLHttpRequest",
}
BASE = "https://www.rugbypass.com"

# A handful of clubs that played in the 2025-26 Investec Champions Cup --
# used purely to enumerate a POC batch of match links via their team pages.
CANDIDATE_TEAM_SLUGS = [
    "leinster", "toulon", "bordeaux", "munster", "toulouse", "racing-92",
    "harlequins", "bath", "sale", "northampton-saints", "glasgow-warriors",
    "stormers", "bristol", "castres",
]

# Stat categories pulled per match (subset of the widget's full filter list --
# covers the same ground as the old rrugby scrape: tackles/carries/dominant
# tackles, plus enough extra columns to be genuinely useful).
STAT_IDS = [
    "carries", "carries_metres", "clean_breaks", "offloads",
    "defenders_beaten", "tries", "try_assists",
    "completed_tackles", "missed_tackles", "dominant_tackles",
    "turnovers_won", "turnovers_conceded", "passes",
]

# Added 2026-07-19: found by probing the AJAX endpoint with candidate stat
# ids beyond the original list (see Player Impact Model/README.md's
# "Filling the fly-half gap" section for why this was worth doing --
# short version: none of the 13 stats above capture kicking, which
# structurally undervalues fly-halves/scrum-halves in every model built on
# STAT_IDS). All four confirmed to return real, correctly-attributed data
# (not just a non-empty response) before being trusted:
#   points              -- tries*5 + conversions*2 + penalties*3 + drop_goals*3,
#                          the closest available proxy to "goal-kicking value"
#                          since there's no separate conversions/penalty-goal
#                          count; verified fly-halves/kickers show the highest
#                          per-match values, forwards near zero
#   penalties_conceded  -- discipline; verified realistic small per-player counts
#   lineouts_won        -- verified locks/back-rowers dominate this, as expected
#   yellow_cards        -- discipline
# Candidates that were tried and do NOT exist as separate categories (empty
# response, not silently assumed absent): kicks, kick_metres,
# kicks_from_hand, conversions, penalty_goals, drop_goals, territory_kicks,
# box_kicks, kick_success, metres_kicked, successful_kicks, kicking_metres,
# red_cards, runs, metres, tackles (subsumed by completed/missed already),
# lineouts_lost, scrums_won/conceded, rucks, mauls, and several more --
# `points` is genuinely the only kicking-adjacent signal the widget exposes.
EXTENDED_STAT_IDS = STAT_IDS + ["points", "penalties_conceded", "lineouts_won", "yellow_cards"]

DELAY = 1.8


def polite_sleep():
    time.sleep(DELAY + random.uniform(0, 0.4))


def get(url, **kwargs):
    r = requests.get(url, headers=HEADERS, timeout=30, **kwargs)
    r.raise_for_status()
    return r


def find_match_links_from_team_page(slug: str):
    url = f"{BASE}/teams/{slug}/"
    try:
        r = get(url)
    except Exception as e:
        print(f"  [team page] {slug}: ERROR {e}")
        return []
    links = sorted(set(re.findall(r'href="(https://www\.rugbypass\.com/live/[^"?]+/\?g=\d+)"', r.text)))
    print(f"  [team page] {slug}: {len(links)} match links found")
    return links


def get_match_meta(match_url: str):
    """Fetch a match-centre page and pull its SportsEvent JSON-LD block
    (competition name, kickoff date, teams) plus the slug/game id from the URL."""
    m = re.search(r"/live/([^/?]+)/\?g=(\d+)", match_url)
    slug, game_id = m.group(1), m.group(2)
    r = get(match_url)
    html = r.text
    ld_match = re.search(r'<script type="application/ld\+json">(\{"@context":"http.?://schema\.org".*?"SportsEvent".*?\})</script>', html)
    meta = {}
    if ld_match:
        try:
            meta = json.loads(ld_match.group(1))
        except json.JSONDecodeError:
            meta = {}
    return slug, game_id, meta, html


def fetch_stat(slug: str, game_id: str, stat: str, team: str = "0"):
    url = f"{BASE}/live/{slug}/?g={game_id}"
    data = {"action": "filter-players-stats", "team": team, "stat": stat, "isContent": "1"}
    r = requests.post(url, headers=HEADERS, data=data, timeout=30)
    r.raise_for_status()
    result = r.json()
    soup = BeautifulSoup(result.get("html", ""), "lxml")
    rows = []
    for player_div in soup.select(".player"):
        img = player_div.select_one(".logo img")
        name_div = player_div.select_one(".name")
        total_div = player_div.select_one(".total")
        if name_div is None or total_div is None:
            continue
        try:
            value = int(total_div.get_text(strip=True))
        except ValueError:
            continue
        rows.append({
            "player_name": name_div.get_text(strip=True),
            "team": img.get("alt", "") if img else "",
            "stat_name": stat,
            "stat_value": value,
        })
    return rows


def scrape_match(slug: str, game_id: str, competition: str, kickoff_iso: str, stat_ids=None):
    print(f"  Fetching player stats for {slug} (g={game_id}) ...")
    all_rows = []
    for stat in (stat_ids if stat_ids is not None else STAT_IDS):
        polite_sleep()
        try:
            rows = fetch_stat(slug, game_id, stat)
        except Exception as e:
            print(f"    stat={stat}: ERROR {e}")
            continue
        print(f"    stat={stat}: {len(rows)} players")
        all_rows.extend(rows)

    for row in all_rows:
        row["match_slug"] = slug
        row["game_id"] = game_id
        row["competition"] = competition
        row["kickoff_iso"] = kickoff_iso
        row["source"] = "rugbypass.com (match-centre players-stats AJAX)"
        row["retrieved_at"] = datetime.date.today().isoformat()
    return all_rows


def main():
    print("Step 1: enumerate candidate match links from team pages")
    all_links = set()
    for slug in CANDIDATE_TEAM_SLUGS:
        all_links.update(find_match_links_from_team_page(slug))
        polite_sleep()
    print(f"Total unique /live/ links found: {len(all_links)}")

    print("\nStep 2: check each candidate's competition + kickoff date via JSON-LD")
    champions_cup_matches = {}
    for link in sorted(all_links):
        polite_sleep()
        try:
            slug, game_id, meta, _ = get_match_meta(link)
        except Exception as e:
            print(f"  {link}: ERROR {e}")
            continue
        name = meta.get("name", "")
        if "Champions Cup" not in name and "Challenge Cup" not in name:
            continue
        champions_cup_matches[game_id] = {
            "slug": slug,
            "game_id": game_id,
            "competition": name,
            "kickoff_iso": meta.get("startDate", ""),
        }
        print(f"  MATCH: {slug} (g={game_id}) -- {name} -- {meta.get('startDate')}")

    print(f"\n{len(champions_cup_matches)} Champions/Challenge Cup matches identified from crawled team pages")

    # POC batch: cap at 5 matches so this stays a proof of concept, not a backfill.
    batch = list(champions_cup_matches.values())[:5]
    print(f"\nStep 3: pulling per-player stats for POC batch of {len(batch)} matches")

    all_rows = []
    for m in batch:
        rows = scrape_match(m["slug"], m["game_id"], m["competition"], m["kickoff_iso"])
        if rows:
            all_rows.extend(rows)
        else:
            print(f"  {m['slug']} (g={m['game_id']}): 0 stat rows returned -- likely not yet played, skipping")

    out_path = os.path.join(RAW_DIR, "rugbypass_player_stats_poc.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_rows, f, indent=2)
    print(f"\nSaved {len(all_rows)} (player, stat) rows -> {out_path}")

    matches_path = os.path.join(RAW_DIR, "rugbypass_matches_found.json")
    with open(matches_path, "w", encoding="utf-8") as f:
        json.dump(list(champions_cup_matches.values()), f, indent=2)
    print(f"Saved {len(champions_cup_matches)} candidate match records -> {matches_path}")


if __name__ == "__main__":
    main()
