# Rugby Union Data Collection — Instructions for Claude Code

## Objective
Gather as much free, publicly available **rugby union** data as possible to
supplement an existing match-results dataset. Do NOT collect rugby league data
(NRL, Super League, etc.) — union only. Prioritize player stats, team stats,
rankings, and competition metadata that aren't already covered by results data.
Organize everything into a clean local data directory with consistent naming, and
produce a manifest describing what was collected, from where, and any gaps or failures.

Work incrementally, commit progress often, and log every source attempted (success or
failure) so nothing has to be re-discovered later.

---

## 0. Setup

1. Create a working directory structure:
   ```
   rugby_data/
     raw/              # untouched downloads/scrapes, one subfolder per source
     processed/         # cleaned/normalized CSVs
     logs/               # per-source run logs
     MANIFEST.md         # running log of what was collected
   ```
2. Create a Python virtual environment. Install as needed: `pandas`, `requests`,
   `beautifulsoup4`, `scrapy`, `kagglehub` (or `kaggle` CLI), `lxml`, `pyyaml`.
3. Check for a `KAGGLE_USERNAME` / `KAGGLE_KEY` or `kaggle.json` — if missing, note in
   MANIFEST that Kaggle datasets need manual download via browser, and skip
   programmatic pulls for those (don't block on it).
4. Respect robots.txt and add delays (1–2s) between requests on any scraper. Don't
   hammer any single host.

---

## 1. Priority sources to pull (in order)

### A. `rugbypy` (Python package) — HIGH PRIORITY, easiest win
Maintained, free, pip-installable, updated daily. Covers ~8000 players, 250+ teams,
6000+ games across 2022–2025 seasons (union).

```
pip install rugbypy
```
Pull and save to `raw/rugbypy/`:
- `fetch_all_matches()` — all matches
- `fetch_all_teams()` — team registry
- `fetch_team_stats(team_id=...)` for every team in the registry
- `fetch_all_players()` — player registry
- `fetch_player_stats(player_id=...)` for every player (this will be many calls —
  batch it, cache aggressively, and checkpoint progress to disk so it can resume if
  interrupted)
- `fetch_all_competitions()` (or equivalent) — competition metadata

Save each as its own CSV/parquet in `raw/rugbypy/`. Expect this to take a while for
player-level stats given the volume — checkpoint every N players.

### B. `transientlunatic/Rugby-Data` (GitHub) — HIGH PRIORITY
JSON/YAML scoring data, auto-updated, covering Premiership, Top 14, Pro D2, Celtic
League, Champions/Challenge Cup, RFU Championship.

```
git clone https://github.com/transientlunatic/Rugby-Data.git raw/transientlunatic
```
Convert YAML/JSON files into normalized CSVs in `processed/`. Note season/competition
coverage gaps documented in that repo's README so we know what's NOT there.

### C. Kaggle datasets — pull whatever is accessible
Try `kagglehub` or `kaggle datasets download` for each of these (skip gracefully if
auth isn't configured, and note it in MANIFEST):
- `lylebegbie/international-rugby-union-results-from-18712022` (historical Test
  results 1871–2024 — useful for cross-checking/backfilling your existing results
  dataset)
- `patricknaylor/its-rugby-player-data` (player data, major union clubs)
- `cianmcgovernleahy/six-nations-historical-data` (squads + historical performance)
- `simfour/rugby-6-nations-results-2000-2024`
- `danieljorna/6-nations-rugby-files` (game logs + team ranking points)
- `oliviersportsdata/sample-world-rugby-master` (this dataset combines union + league
  closing odds — 2008–2026 across 17 competitions. Pull it, but filter to union
  competitions only during processing and drop any league rows)

Save raw downloads to `raw/kaggle/<dataset-name>/`.

### D. Rankings data
- Wikimedia Commons tabular data: `https://commons.wikimedia.org/wiki/Data:Men's_World_Rugby_rankings.tab`
  — fetch via its raw data endpoint (append `?action=raw` or use the Commons API) and
  save to `raw/rankings/wikimedia_mens_rankings.csv`.
- `dirknbr/rugby-elo` (GitHub) — clone and check if it has a static ratings table or
  reusable Elo computation script: `git clone https://github.com/dirknbr/rugby-elo.git raw/rugby-elo`

### E. Player biographical / historical data
- `hautahi/Rugby-Wanderers` (GitHub) — clone and pull `main_data.csv` directly
  (names, stats, birthplaces for all Test players of major nations):
  ```
  git clone https://github.com/hautahi/Rugby-Wanderers.git raw/rugby-wanderers
  ```

---

## 2. Secondary / opportunistic sources (attempt only if time permits)

These involve scraping ESPN Scrum / StatsGuru via undocumented endpoints — they're
free but fragile and may break or violate ToS at scale. Use lightly, for personal/
research use only, with delays between requests, and stop if you hit errors or
blocks — don't try to work around blocking.

- `francoissharpe/rugby-data-scraper` — Scrapy spider for espnscrum.com
- `hans-brgs/rugby-data-scraper` — ETL from ESPN's hidden API (heavier: ~10-12k
  requests per season scraped — only run this if genuinely needed, and rate-limit
  hard)
- `boudrejp/RugbyStats` — exploration of ESPN StatsGuru
- `harryarthur/Rugby-Data-Scraper` — scrapes by team/date range
- `punkstar/rugby-data-api` — wrapper for public fixture/result data
- `walsh06/python_rugby` — pulls player-level stats (e.g. tackles) from ESPN

### API-Sports Rugby API
Requires a free-tier API key (register at api-sports.io). If a key is available,
pull leagues/teams/standings/games. If not, note in MANIFEST and skip — don't
prompt for paid tiers.

---

## 3. Normalize to the existing results dataset

Before processing anything else, inspect the existing match-results dataset (dates,
team names, results, spanning history) that already exists in this project/repo.
Treat it as the canonical schema and canonical team-naming convention — every new
source gets conformed to it, not the other way around.

1. **Load and profile the existing dataset first.** Identify its exact column names,
   date format (e.g. `YYYY-MM-DD` vs `DD/MM/YYYY`), how it represents scores (e.g.
   separate `home_score`/`away_score` vs a single `result` string), and how it names
   teams (e.g. `New Zealand` vs `NZ` vs `New Zealand All Blacks`).
2. **Build a team-name mapping table** (`processed/team_name_map.csv`) with columns
   like `raw_name, source, canonical_name`. Every new source will use different
   naming/abbreviation conventions (rugbypy team IDs, ESPN long names, Kaggle
   abbreviations, Wikimedia rankings names, etc.) — map all of them to the exact
   team names used in the existing dataset. Flag any team that appears in a new
   source but has no match in the existing dataset (e.g. a club team, a minor
   union, or a renamed federation) rather than guessing.
3. **Conform dates** to the same format and timezone/date convention as the existing
   dataset. Watch for sources that only give a season or round rather than an exact
   date — keep those as-is but flag them, don't fabricate a date.
4. **Conform match/result representation** to match the existing schema exactly
   (same column names, same score types, same home/away convention). If the existing
   dataset has a specific unique key for a match (e.g. `date + home_team + away_team`),
   compute that same key for every new source so records can be joined/deduplicated
   against it directly.
5. **Match new records against the existing dataset** using the shared key from step 4:
   - If a match already exists in the existing dataset, don't duplicate it in the
     merged match-level output — instead, use it as an anchor to attach any new
     supplementary data (e.g. player stats, team stats) via that same key.
   - If a match doesn't exist in the existing dataset (i.e. it's genuinely new
     history), add it to a clearly separate `new_matches.csv` rather than silently
     merging it in, so it can be reviewed before being appended to the canonical file.
   - Where two sources disagree on the result for what looks like the same match
     (score mismatch, date off by a day, etc.), log it to `data_conflicts.csv` for
     manual review rather than picking one automatically.
6. Produce a final `processed/matches_normalized.csv` that uses the existing
   dataset's exact schema/team names, plus a `source` and `retrieved_at` column
   appended for provenance, ready to be concatenated onto the existing dataset after
   review.

---

## 4. Processing & deduplication (non-match data)

1. Normalize all player-level data to:
   `player_id, player_name, team, date, competition, stat_name, stat_value, source`
   — using the same canonical team names and date format established above.
2. Cross-check overlapping sources for the same matches (e.g. rugbypy vs.
   transientlunatic vs. Kaggle historical results) — flag but don't silently
   discard conflicts; keep a `data_conflicts.csv` noting discrepancies (e.g.
   different scorelines for the same fixture) for manual review.
3. Keep `source` and `retrieved_at` columns on everything so provenance is traceable.

---

## 5. Deliverables

- `rugby_data/processed/matches_normalized.csv` — new match records conformed to the
  existing dataset's schema, deduplicated against it, ready for review/append
- `rugby_data/processed/` — other cleaned, normalized CSVs, one file per data type
  (players, teams, rankings, competitions)
- `rugby_data/processed/team_name_map.csv` — full mapping of every raw team name
  encountered to its canonical name in the existing dataset
- `rugby_data/processed/data_conflicts.csv` — any disagreements between sources or
  against the existing dataset, for manual review
- `rugby_data/MANIFEST.md` — for each source: what was pulled, row counts, date
  ranges/competitions covered, any auth/access blockers, and known gaps
- `rugby_data/logs/` — raw logs per source for debugging later

## 6. Notes / constraints
- Don't pay for anything or sign up for paid tiers — flag it instead and move on.
- Don't attempt to bypass paywalls, CAPTCHAs, or explicit blocking.
- Favor breadth first (get something from every source above) over exhaustively
  completing one source before moving to the next — come back for deeper pulls
  (e.g. full player stat histories) once the full landscape is mapped.
- Never silently overwrite or alter the existing results dataset — all new/matched
  data goes into clearly separate output files for review before merging.
