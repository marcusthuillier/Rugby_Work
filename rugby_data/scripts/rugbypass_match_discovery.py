"""
rugbypass_match_discovery.py
Solves the match-discovery gap flagged in fetch_rugbypass_stats.py / MANIFEST.md
section 8: that script proved the per-player stats AJAX call works, but had no
reliable, non-time-sensitive way to find match ids to feed it (the fixtures page
is a Vue app whose season-switch AJAX wasn't crackable, and crawling club team
pages returns nothing off-season since those pages only list each team's most
recent ~10-15 matches).

--- What actually works: rugbypass.com/sitemap.xml ---
robots.txt (rugbypass.com/robots.txt) has a `Sitemap:` directive pointing at
https://www.rugbypass.com/sitemapindex.xml, which in turn points at
https://www.rugbypass.com/sitemap.xml. That file lists ~24,400 URLs, of which
~2,400 are `/live/<team-a>-vs-<team-b>/` pages -- one canonical URL per unique
*team pairing* the site has ever tracked (not one per game). This sidesteps the
Vue AJAX problem entirely and isn't time-sensitive (it's not "recently played",
it's "every pairing on record").

Two things had to be reverse-engineered about what these pairing pages contain,
verified live against real matches before relying on either:

1. The bare `/live/<slug>/` page is NOT itself a fixture list -- it renders
   whichever ONE match is "current" for that pairing (its own JSON-LD reflects
   that one game). But every `/live/<slug>/` page also links to a companion
   `/live/<slug>/head-to-head/` page, which -- confirmed by inspecting the raw
   HTML of `leinster-vs-munster/head-to-head/` -- has a `previous-results`
   section listing the **last up to 5 meetings** between that exact pair, each
   as a self-contained block with competition name, both team names, score,
   date, and a `?g=<game_id>` link -- no extra per-match request needed to get
   that metadata (confirmed: none of it requires the JSON-LD/stats POST calls
   at all, those are only needed later for the actual per-player numbers).
2. `?g=<game_id>` on the bare `/live/<slug>/` URL renders that *specific*
   historical match (verified: `leinster-vs-munster/?g=947189` correctly
   rendered "Munster vs Leinster - United Rugby Championship ... 2025-12-27",
   not the pairing's current/default match) -- i.e. the existing
   `fetch_stat`/`scrape_match` functions in fetch_rugbypass_stats.py, which
   already take (slug, game_id) separately and build this exact URL, work
   unmodified against every game id this script finds.

--- Getting from "2,400 pairings sitewide" to "Champions Cup pairings" ---
The sitemap doesn't label which sport/competition a pairing belongs to, so this
narrows the ~2,400 pairing slugs to a candidate set before fetching any
head-to-head pages: it reads the already-collected `processed/epcr_matches.csv`
(section 6 of MANIFEST.md) for the most recent complete Champions Cup season on
file (2024-2025) to get the 24 participating club names, maps each to its
rugbypass.com slug token (CLUB_SLUG_OVERRIDES -- these differ from a naive
slugify because rugbypass drops sponsor prefixes and uses short forms, e.g.
"Hollywoodbets Sharks" -> "sharks", "Stade Rochelais" -> "la-rochelle"), then
keeps only sitemap pairing slugs where BOTH teams are in that 24-club set (242
of the 2,409 total pairings). Only those 242 head-to-head pages are fetched --
this is a candidate filter to avoid crawling all 2,409 pairings, not a
guarantee every candidate pairing is actually a Champions Cup fixture (many
of these clubs also share a domestic league, e.g. two URC or two Top 14 sides,
so plenty of candidate pairings' last-5-meetings are pure domestic matches).
Each fetched pairing's last-5-meetings are individually checked for "Champions
Cup"/"Challenge Cup" in their own `comp` text before being kept -- nothing is
assumed true just because both clubs are on the candidate list.

Validated 2026-07-12: 242 candidate pairings fetched, 330 unique Champions/
Challenge Cup matches recovered (299 Investec Champions Cup, 31 Challenge Cup),
spanning 2016-2026 (see raw/rugbypass/rugbypass_champions_cup_matches.json).

A 3-match sample spanning different years was run through the existing
fetch_stat/scrape_match pipeline end-to-end to confirm real per-player stats
come back for discovered ids, not just that ids were found (see
raw/rugbypass/validation_sample_stats.json) -- and this surfaced one more thing
worth knowing before treating all 330 as usable: **game ids come in two
formats, and only one of them has stats behind it.** Short numeric ids (e.g.
`943397`, `218104`) return real per-player data all the way back to 2016 --
confirmed on samples from 2017, 2018, 2025. Long date-encoded ids (e.g.
`20191215110205`) return zero rows for every stat category, no error, just
empty -- confirmed on two 2019 matches. Checked the full 330-match set: 285
have a short id (2016-2026, continuous), 45 have a long id and are
concentrated almost entirely in 2019-2020 (29 + 16) -- looks like a stats-
provider migration gap for that specific window, not a general reliability
problem with older matches. **Usable coverage is 285/330 matches (86%), not
330.**

1.7-2.1s delay between every request (sitemap fetches are one-off), single
threaded. robots.txt allows /live/... unconditionally for ClaudeBot/
anthropic-ai and has no rule covering /sitemap*.xml or /live/.../head-to-head/.
"""
import os
import re
import json
import time
import random
import datetime
import requests
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RAW_DIR = os.path.join(ROOT, "rugby_data", "raw", "rugbypass")
PROCESSED_DIR = os.path.join(ROOT, "rugby_data", "processed")
os.makedirs(RAW_DIR, exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
}
BASE = "https://www.rugbypass.com"

DELAY = 1.9


def polite_sleep():
    time.sleep(DELAY + random.uniform(0, 0.4))


def get(url, **kwargs):
    r = requests.get(url, headers=HEADERS, timeout=30, **kwargs)
    r.raise_for_status()
    return r


# --- Step 1: sitemap -> full list of /live/<slug>/ pairing pages ------------

def fetch_all_live_pairing_slugs(use_cache=True):
    cache_path = os.path.join(RAW_DIR, "sitemap_live_slugs.json")
    if use_cache and os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            return json.load(f)

    idx = get(f"{BASE}/sitemapindex.xml").text
    sitemap_urls = re.findall(r"<loc>([^<]+)</loc>", idx)
    main_sitemap_url = next((u for u in sitemap_urls if u.rstrip("/").endswith("sitemap.xml")), None)
    if main_sitemap_url is None:
        raise RuntimeError(f"Could not find main sitemap.xml in sitemapindex.xml entries: {sitemap_urls}")

    polite_sleep()
    xml = get(main_sitemap_url).text
    locs = re.findall(r"<loc>(https://www\.rugbypass\.com/live/[^<]+)</loc>", xml)
    slugs = sorted({m.group(1) for l in locs if (m := re.search(r"/live/([a-z0-9-]+)/$", l))})

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(slugs, f, indent=2)
    print(f"Sitemap: {len(locs)} /live/ URLs -> {len(slugs)} unique pairing slugs (cached to {cache_path})")
    return slugs


# --- Step 2: candidate club slugs for a competition -------------------------

# rugbypass.com slug tokens differ from a naive slugify of the official/
# sponsored club name (sponsor prefixes dropped, short forms used). Verified
# by grepping these tokens against the live sitemap output.
CLUB_SLUG_OVERRIDES = {
    "asm clermont auvergne": "clermont",
    "bath rugby": "bath",
    "benetton rugby": "benetton",
    "bristol bears": "bristol",
    "castres olympique": "castres",
    "dhl stormers": "stormers",
    "exeter chiefs": "exeter-chiefs",
    "glasgow warriors": "glasgow",
    "harlequins": "harlequins",
    "hollywoodbets sharks": "sharks",
    "leicester tigers": "leicester",
    "leinster rugby": "leinster",
    "munster rugby": "munster",
    "northampton saints": "northampton",
    "rc toulon": "toulon",
    "racing 92": "racing-92",
    "sale sharks": "sale",
    "saracens": "saracens",
    "stade francais paris": "stade-francais",
    "stade rochelais": "la-rochelle",
    "stade toulousain": "toulouse",
    "ulster rugby": "ulster",
    "union bordeaux-bégles": "bordeaux",
    "vodacom bulls": "bulls",
}


def naive_slugify(name):
    s = name.lower().strip()
    s = re.sub(r"[^a-z0-9]+", "-", s)
    return s.strip("-")


def get_candidate_club_slugs(competition_key="champions_cup", season=None):
    """Read the already-collected EPCR fixture list (MANIFEST section 6) for
    the most recent season on file and map its team names to rugbypass slug
    tokens. This is only a candidate filter -- it doesn't assume rugbypass
    tracks the exact same season, just that Champions/Challenge Cup club
    membership is fairly stable year to year."""
    epcr_path = os.path.join(PROCESSED_DIR, "epcr_matches.csv")
    df = pd.read_csv(epcr_path)
    df = df[df["competition_key"] == competition_key]
    if season is None:
        season = sorted(df["season"].unique())[-1]
    sub = df[df["season"] == season]
    raw_names = sorted(set(sub["home_team_raw"]) | set(sub["away_team_raw"]))

    slugs = {}
    unmapped = []
    for name in raw_names:
        key = name.lower().strip()
        if key in CLUB_SLUG_OVERRIDES:
            slugs[name] = CLUB_SLUG_OVERRIDES[key]
        else:
            slugs[name] = naive_slugify(name)
            unmapped.append(name)

    print(f"Candidate clubs for {competition_key} {season}: {len(raw_names)} teams, "
          f"{len(unmapped)} used naive-slugify fallback (not in override dict): {unmapped}")
    return season, set(slugs.values())


def filter_candidate_pairings(all_slugs, candidate_club_slugs):
    pairs = []
    for s in all_slugs:
        if "-vs-" not in s:
            continue
        a, b = s.split("-vs-", 1)
        if a in candidate_club_slugs and b in candidate_club_slugs:
            pairs.append(s)
    return sorted(pairs)


def build_token_set(all_slugs):
    """All individual team tokens that appear on either side of any '-vs-'
    pairing slug in the sitemap. Used to *verify* a candidate slug mapping
    actually exists on the live site rather than trusting naive slugify or
    an override table blindly."""
    tokens = set()
    for s in all_slugs:
        if "-vs-" in s:
            a, b = s.split("-vs-", 1)
            tokens.add(a)
            tokens.add(b)
    return tokens


def get_candidate_club_slugs_from_names(names, extra_overrides=None, all_slugs=None):
    """Generalized version of get_candidate_club_slugs() for competitions that
    don't have an EPCR fixture list to source team names from (Six Nations,
    URC, Top 14, Premiership, etc. -- see MANIFEST.md section 9's "Not yet
    done" list and the Task 2 brief that extended this script). Maps each
    raw team name to a rugbypass slug token via CLUB_SLUG_OVERRIDES +
    extra_overrides (checked first) + naive_slugify fallback, then verifies
    the resulting token actually appears somewhere in the live sitemap's
    pairing slugs before trusting it -- a naive-slugify guess that isn't
    confirmed present on the site is left unmapped and reported, never
    silently used, per this collection's established don't-guess convention.
    """
    if all_slugs is None:
        all_slugs = fetch_all_live_pairing_slugs()
    token_set = build_token_set(all_slugs)
    overrides = dict(CLUB_SLUG_OVERRIDES)
    if extra_overrides:
        overrides.update(extra_overrides)

    slugs = {}
    unmapped = []
    for name in names:
        key = name.lower().strip()
        slug = overrides.get(key, naive_slugify(name))
        if slug in token_set:
            slugs[name] = slug
        else:
            unmapped.append(name)
    if unmapped:
        print(f"  UNMAPPED (slug not confirmed in live sitemap token set): {unmapped}")
    return slugs, unmapped


# --- Step 3: head-to-head page -> up to last 5 meetings, fully described ----

GAME_BLOCK_RE = re.compile(
    r'<a href="https://www\.rugbypass\.com/live/([a-z0-9-]+)/head-to-head/\?g=(\d+)" class="game">(.*?)</a>',
    re.DOTALL,
)
COMP_RE = re.compile(r'<div class="comp">\s*(.*?)\s*</div>')
TEAM_ALT_RE = re.compile(r'<img[^>]*alt="([^"]*)"')
SCORE_RE = re.compile(r'<div class="scores">\s*<div>\s*(\d+)\s*-\s*(\d+)\s*</div>\s*([^<]+?)\s*</div>')


def fetch_head_to_head(slug):
    """Fetch /live/<slug>/head-to-head/ and parse its previous-results section
    into up to 5 fully-described historical meetings (game_id, competition,
    home/away team, score, date) -- all present in this one page, no extra
    per-match request needed for this metadata."""
    url = f"{BASE}/live/{slug}/head-to-head/"
    try:
        r = get(url)
    except Exception as e:
        print(f"  [h2h] {slug}: ERROR {e}")
        return []
    html = r.text
    idx = html.find('class="previous-results')
    if idx == -1:
        return []
    end = html.find("other-fixtures", idx)
    section = html[idx: end if end != -1 else idx + 8000]

    rows = []
    for m in GAME_BLOCK_RE.finditer(section):
        block_slug, game_id, block = m.group(1), m.group(2), m.group(3)
        if block_slug != slug:
            continue  # defensive: only same-pairing blocks
        comp_m = COMP_RE.search(block)
        alts = TEAM_ALT_RE.findall(block)
        score_m = SCORE_RE.search(block)
        if not (comp_m and len(alts) >= 2 and score_m):
            continue
        rows.append({
            "slug": slug,
            "game_id": game_id,
            "competition": comp_m.group(1).strip(),
            "home_team": alts[0],
            "away_team": alts[1],
            "home_score": int(score_m.group(1)),
            "away_score": int(score_m.group(2)),
            "date_text": score_m.group(3).strip(),
        })
    return rows


def parse_date_text(date_text):
    """rugbypass renders these as 'DD Mon YY', e.g. '27 Dec 25'."""
    try:
        return datetime.datetime.strptime(date_text, "%d %b %y").date().isoformat()
    except ValueError:
        return None


# --- Step 4: orchestration ---------------------------------------------------

def discover_matches_for_candidates(candidate_club_slugs, competition_keywords, all_slugs=None):
    """Generic version of the discovery loop: given an already-resolved set of
    candidate rugbypass club slug tokens and the competition-name keyword(s)
    to keep, fetch every candidate pairing's head-to-head page and return the
    unique matches whose competition text matches one of the keywords. Used
    by discover_matches() (Champions/Challenge Cup) and by the Task 2
    per-competition discovery entry points (Six Nations, URC, Top 14,
    Premiership, ...) so the actual network/parsing logic lives in one place."""
    if all_slugs is None:
        all_slugs = fetch_all_live_pairing_slugs()
    candidate_pairs = filter_candidate_pairings(all_slugs, candidate_club_slugs)
    print(f"{len(candidate_pairs)} candidate pairings to check (both teams in the "
          f"{len(candidate_club_slugs)}-club candidate set)")

    found = {}
    for i, slug in enumerate(candidate_pairs):
        polite_sleep()
        rows = fetch_head_to_head(slug)
        kept = [row for row in rows if any(kw in row["competition"] for kw in competition_keywords)]
        if kept:
            print(f"  [{i+1}/{len(candidate_pairs)}] {slug}: {len(rows)} meetings, "
                  f"{len(kept)} match competition keyword(s)")
        for row in kept:
            row["date_iso"] = parse_date_text(row["date_text"])
            found[row["game_id"]] = row

    matches = list(found.values())
    print(f"\n{len(matches)} unique matches discovered across {len(candidate_pairs)} candidate pairings")
    return matches, candidate_pairs


def discover_matches(competition_keywords=("Champions Cup", "Challenge Cup"),
                      competition_key="champions_cup", season=None):
    all_slugs = fetch_all_live_pairing_slugs()
    season, candidate_club_slugs = get_candidate_club_slugs(competition_key, season)
    matches, _ = discover_matches_for_candidates(candidate_club_slugs, competition_keywords, all_slugs)
    return matches


def main():
    matches = discover_matches()
    out_path = os.path.join(RAW_DIR, "rugbypass_champions_cup_matches.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(matches, f, indent=2)
    print(f"Saved {len(matches)} match records -> {out_path}")

    # quick honest breakdown
    by_comp = {}
    for m in matches:
        by_comp[m["competition"]] = by_comp.get(m["competition"], 0) + 1
    print("By competition:", by_comp)
    seasons_seen = sorted({m["date_iso"][:4] for m in matches if m["date_iso"]})
    print("Years seen:", seasons_seen)


if __name__ == "__main__":
    main()
