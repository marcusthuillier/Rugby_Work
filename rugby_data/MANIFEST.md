# Rugby Union Data Collection — MANIFEST

Collection run: 2026-07-11. Working root: `rugby_data/` inside the `Rugby_Work` git repo.
Python venv: `rugby_data_venv/` (not tracked in git — recreate with
`python -m venv rugby_data_venv` then `pip install pandas requests beautifulsoup4 lxml pyyaml
kagglehub openpyxl rugbypy`).

Scope reminder: rugby **union** only. Rugby league rows encountered in mixed-sport
sources were filtered out during processing (see `sample_world_rugby_union_odds.csv`).

---

## 0. Existing match-results dataset — profiling (per spec section 3)

Before pulling anything new, the repo's existing match/fixture files were inspected to find
the canonical dataset:

| File | Rows | Schema | Status |
|---|---|---|---|
| `ELOR/Datasets/fixtures.csv` | 25,612 | `Year,Home_Team,Home_Score,Away_Score,Away_Team,Date` (Date = `M/D/YYYY`, no zero-padding) | **Canonical.** Tracked in git, actively updated by `ELOR/fetch_results.py` from the World Rugby API (most recent commit: "EloR ratings to July 6 2026"). Used directly by the ELO pipeline. 1,082 unique team names (national teams, provinces, and merged club competitions). |
| `ELOR/Datasets/rugby_data_github.csv` | 9,626 | same wide schema | Historical/backup. This was the GitHub-sourced club-competition data merged into `fixtures.csv` in commit `07ac764` ("Expand dataset to 25,448 games"). Kept for provenance, not used going forward. |
| `ELOR/Datasets/fixtures_api.csv` | 14,215 | same schema | Historical/backup snapshot of `fixtures.csv` from an earlier merge stage (pre `rugby_data_github.csv` merge). Gitignored already. |
| `ELOR/Datasets/fixtures_backup.csv` | 14,129 | same schema | Manual backup snapshot, slightly older than `fixtures_api.csv`. Gitignored already. |
| `ELOR/Datasets/fixtures_pre_github_merge.csv` | — | same schema | Named for exactly what it is — the pre-merge snapshot. Gitignored already. |
| `ELOR/Datasets/results.csv` | 2,784 | `date,home_team,away_team,home_score,away_score,competition,stadium,city,country,neutral,world_cup` | **Not the working dataset.** Richer per-match metadata (venue, neutral-ground flag, World Cup flag) but only international Tests 1871–2024, and no script in the repo reads it. Confirmed byte-for-byte identical (2,784 rows, same header/content) to the Kaggle dataset `lylebegbie/international-rugby-union-results-from-18712022` pulled in this run — i.e. this file's original source. Gitignored already ("download manually"). |
| `Betting Model/match_meta.csv` | 5,880 | `Date,Home_Team,Away_Team,Competition,Rankings_Weight,Venue_Country` | Companion metadata table (competition name + rankings weight), joined onto `fixtures.csv` by `Betting Model/features.py`. Not itself a results table (no scores). Not treated as canonical, but its `Competition` values were used as a sanity check for the new `competitions.csv`. |

**Decision:** `ELOR/Datasets/fixtures.csv` is the canonical match-results dataset. All new
match data below is conformed to its exact schema and team-naming convention, and matched
against it using the key `(date, Home_Team, Away_Team)`.

**Never modified.** No new data was written into `fixtures.csv`, `results.csv`, or
`match_meta.csv`. All new/matched output lives under `rugby_data/processed/`.

---

## 1. Priority sources (section 1 A–E of the spec)

### A. `rugbypy` (pip package) — DONE
Installed via `pip install rugbypy` (v3.0.0). Its `__init__.py` exports nothing — functions
live in `rugbypy.match`, `rugbypy.team`, `rugbypy.player`, `rugbypy.competition`,
`rugbypy.venue` and are thin wrappers around parquet files hosted on
`github.com/seanyboi/rugbydata` (the actual upstream data source).

Pulled to `raw/rugbypy/` (all as CSV, converted from parquet):

| Pull | Rows | Notes |
|---|---|---|
| `match_registry.csv` | 682 | match_id/home_team/away_team/date only, **no scores** — not usable as a match-result source on its own. Doc's claim of "6000+ games" was not borne out by the live registry; only 682 matches indexed. |
| `team_registry.csv` | 131 | Includes senior XV clubs/countries plus 7s and women's teams (e.g. "Japan 7s Womens", "England U20") — out of scope for the men's-XV canonical dataset, kept in raw for completeness but flagged unmapped in `team_name_map.csv` rather than forced to match. |
| `player_registry.csv` | 5,276 | Doc claimed ~8,000; live registry had 5,276. |
| `competition_registry.csv` | 22 | |
| `venue_registry.csv` | 116 | |
| `team_stats_all.csv` | 1,363 rows (131/131 teams fetched, 0 failures) | Per-team-per-match advanced stats (carries, tackles, rucks, line breaks, etc.) **plus** score/team_vs_score — this doubles as a match-result candidate (each match appears twice, once per team's perspective; deduplicated by `match_id` in processing). rugbypy does not label home/away, so "team" was treated as home by convention; the dedup/matching logic checks both team orders so this doesn't create false negatives. |
| `player_stats_all.csv` | 5,276/5,276 players attempted, 4,370 with data (906 failed — no stats available for that player, not an error), checkpointed every 50 (resumable) | See below — this was the long pole, now complete. |

**Player stats fetch status:** started as a full run (not a sample) since a timing test showed
~0.4s/player (~35 min for all 5,276), well within budget — no need for the doc's suggested
"batch a subset" fallback. Ran via `raw/rugbypy/fetch_player_stats.py`, which checkpoints to
`raw/rugbypy/player_stats_all.csv` every 50 players and skips already-fetched IDs, so it's
safely resumable with `python fetch_player_stats.py` (no args) if interrupted. **Completed:**
all 5,276 players attempted; 4,370 returned at least one stat row, 906 returned none (players
with no recorded match-level stats in the upstream source — not fetch failures). A one-off bug
(empty `*_failed.csv` checkpoint files crashing `pd.read_csv` with `EmptyDataError` on resume)
was hit and fixed early on.

**Bug fixed:** `rugbypy` package itself has an empty `__init__.py`; you must `import
rugbypy.match`, `rugbypy.team`, etc. directly — `import rugbypy; rugbypy.fetch_all_matches()`
(as literally written in the spec) does not work as-is.

### B. `transientlunatic/Rugby-Data` (GitHub) — DONE
Cloned via `git clone --depth 1` to `raw/transientlunatic/` (gitignored — reproducible, and
has its own nested `.git`). 171 JSON files under `json/` (13 YAML files under `yaml/` are a
subset/duplicate per the repo's own README — JSON used as primary, YAML not converted).

Two different JSON shapes were found across files (not documented in the repo) and both are
handled by `raw/transientlunatic/_convert_to_csv.py`:
- "dict of parallel arrays keyed by match index" (58 files, mostly the older bulk-scraped
  seasons)
- "list of match dicts" (113 files, mostly the newer auto-updated seasons)

Produced:
- `processed/transientlunatic_matches.csv` — **14,897 matches** across Premiership/Aviva
  Premiership, Top 14, Pro D2/Pro-14/Pro12/Celtic League/URC, European Champions/Challenge
  Cup, RFU Championship, Currie Cup, Super Rugby, NPC, and Rugby World Cups 1987–2023,
  end-of-year/mid-year Internationals, and Six Nations.
- `processed/transientlunatic_player_events.csv` — **135,875** individual scoring events
  (try/conversion/penalty/drop goal/missed-kick, with scorer name, minute, team) extracted
  from the same files' per-match lineups — this is well beyond the doc's ask and is the
  single richest player-stat source in the whole collection.

**Coverage gaps (per the repo's own README, and matching what's on disk):** International
results only go through end of 2020 in the dedicated internationals files. English
Premiership 2006-07 through 2021-22 (automated updates cover current seasons; the 2025-2026
RFU Championship season is the only fully-automated Championship season present). Top 14
2006-07 and 2015-16 are flagged incomplete by the repo itself. Pro14 Rainbow Cup not
included at all.

**Bug fixed:** one match (Munster vs Scarlets, celtic 2020-2021) had a literal `"NaT"` string
in its date field (an upstream serialization artifact, not our bug) which a naive
`date.split("T")[0]` mangled into `"Na"`. Fixed by treating `"NaT"` as an explicit missing-date
sentinel.

### C. Kaggle datasets — DONE (all 6, no credentials needed)
No `KAGGLE_USERNAME`/`KAGGLE_KEY`/`kaggle.json` found in the environment. Contrary to the
doc's expectation that this would block programmatic pulls, `kagglehub.dataset_download()`
worked anonymously for all 6 target public datasets (no auth prompt, no error). Saved to
`raw/kaggle/<slug>/` (gitignored — reproducible via `raw/kaggle/_fetch_kaggle.py`).

| Dataset | Rows | Outcome |
|---|---|---|
| `lylebegbie/international-rugby-union-results-from-18712022` | 2,784 | **Confirmed duplicate** of `ELOR/Datasets/results.csv` (see section 0) — used purely as a cross-check source in `normalize_matches.py`: 2,580 rows matched the canonical `fixtures.csv` exactly, 197 were genuinely new (added to `matches_normalized.csv`), 6 had score conflicts (logged). |
| `patricknaylor/its-rugby-player-data` | 51,211 | Player-season stats (points/tries/pens/cards/minutes) across ~428 clubs, many outside the club competitions already in `fixtures.csv` (French lower divisions, South American clubs, etc. — genuinely new coverage). Melted into `processed/players_stats_normalized.csv`. Only season/year given, not exact match dates — flagged via `date_is_season_only=True`, not fabricated. |
| `cianmcgovernleahy/six-nations-historical-data` | 12 Excel sheets, 6–224 rows each | Squads, trophy history, cumulative award counts, coach/ranking/odds history, individual records. Kept as one CSV per sheet under `processed/six_nations_historical/` rather than force-melted (career/aggregate-level data doesn't fit the per-match stat schema cleanly). |
| `simfour/rugby-6-nations-results-2000-2024` | 390 | Six Nations match results 2000–2024. **All 390 matched the existing canonical dataset exactly** — zero new matches, zero conflicts. Good independent confirmation that `fixtures.csv`'s Six Nations coverage is accurate/complete for this window. |
| `danieljorna/6-nations-rugby-files` | `RugbyStats.csv` (6 unions × 18 seasons) + 3 extra files | `RugbyStats.csv` melted into `processed/six_nations_union_performance_ratings.csv` (108 rows, a "High Performance"/numeric union-strength rating per union per year 2003–2020). `HomeData.csv`/`home_matches_with_weather.csv`/`target.csv` are this dataset author's own derived modeling inputs (weather joined to Six Nations home matches, a train/target split) — left in `raw/` only, not processed further; they're a modeling artifact of the original Kaggle author, not source-of-truth data. |
| `oliviersportsdata/sample-world-rugby-master` | 132 total (76 union / 56 league) | **This is a "sample" dataset, not the full 2008–2026/17-competition dataset the doc describes** — only 132 rows total across both codes. Filtered to the 76 Rugby Union rows (dropped 56 Rugby League/NRL/Super League rows per the "union only" constraint) → `processed/sample_world_rugby_union_odds.csv`. Includes betting odds columns (Cote1/CoteX/Cote2), kept as a distinct file rather than merged into `matches_normalized.csv` since its schema (semicolon-delimited, odds-focused) doesn't map cleanly onto the canonical result schema. |

### D. Rankings — DONE
- **Wikimedia Commons** `Data:Men's_World_Rugby_rankings.tab` — fetched via
  `...?action=raw` with a plain `requests.get` (not WebFetch, which summarizes rather than
  returning raw bytes). Returned clean JSON: 1,188 weekly snapshots, 2003-10-06 through
  **2026-07-06** (far more current than a WebFetch summary attempt suggested, which claimed
  data only through March 2023 — that was wrong/stale; the direct fetch is authoritative).
  Saved wide (as the doc specifies) to `raw/rankings/wikimedia_mens_rankings.csv`, and melted
  to tidy long form (`date, team, rank_position`) at `processed/rankings_mens_long.csv`
  (35,640 rows). 26/30 team columns matched the canonical team-name set exactly; the other 4
  (`South_Africa`, `United_States`, `Hong_Kong`, `New_Zealand`) were underscore-separated and
  matched after generic underscore→space cleaning (`United_States` also needed the
  `United States → USA` alias).
- **`dirknbr/rugby-elo`** — cloned to `raw/rugby-elo/` (gitignored). Has a **static ratings
  table** in `readme.md` (15 national teams + 28 Investec Champions/Challenge Cup clubs,
  "last updated Nov 2025") which was regex-parsed into `processed/teams_elo_ratings.csv` (44
  rows). Also ships raw match data used to compute those ratings
  (`match_data_20251102.csv`, 373 international matches; `investec_20251102.csv`, 126 club
  matches) — both run through `normalize_matches.py` as cross-check sources: match_data had
  368/373 already in canonical (2 conflicts, 3 new), investec had only 9/126 already in
  canonical (84 new — expected, since `fixtures.csv` doesn't track this club competition in
  depth) and 33 rows dropped for unmapped club names (e.g. "Bordeaux", "Paris", "Rochelle" —
  short-form club nicknames not present in the canonical team set; logged in
  `team_name_map.csv` rather than guessed).

### E. `hautahi/Rugby-Wanderers` — DONE
Cloned to `raw/rugby-wanderers/` (gitignored). `data/1.main_data.csv` (named exactly that in
the repo, not `main_data.csv` as the doc abbreviates it) — 13,338 player biography rows
(name, team, debut year, position, matches/wins/losses/draws/points/tries, birthplace,
birth country) for major-nation Test players. Saved as
`processed/players_biographical.csv` with team names mapped to canonical (only alias needed:
`NewZealand → New Zealand`, `SouthAfrica → South Africa`).

---

## 2. Secondary / opportunistic sources (section 2 of the spec)

**Deliberately not attempted this run**, per the spec's own prioritization ("attempt only if
time permits" / "favor breadth first ... come back for deeper pulls once the full landscape
is mapped"). Section 1 A–E already produced ~1.1M player-stat rows, ~2,600 new candidate
matches, and full rankings/Elo/biographical coverage — a large enough landscape that the
fragile ESPN-Scrum/StatsGuru scrapers (`francoissharpe`, `hans-brgs`, `boudrejp`,
`harryarthur`, `punkstar`, `walsh06` repos) were not worth the ToS risk and 1-2s-delay time
cost within this pass. Logged here so they aren't silently forgotten:

| Source | Status |
|---|---|
| `francoissharpe/rugby-data-scraper` | Not attempted — deprioritized |
| `hans-brgs/rugby-data-scraper` | Not attempted — deprioritized (doc itself flags this as heavy: ~10-12k requests/season) |
| `boudrejp/RugbyStats` | Not attempted — deprioritized |
| `harryarthur/Rugby-Data-Scraper` | Not attempted — deprioritized |
| `punkstar/rugby-data-api` | Not attempted — deprioritized |
| `walsh06/python_rugby` | Not attempted — deprioritized |
| API-Sports Rugby API | Not attempted — requires a free-tier API key registration at api-sports.io that wasn't available in this environment; per the spec, not blocking on it or signing up. |

If resumed later, do these next (in the order above) — they're the only remaining gap versus
the doc's full source list.

---

## 3–4. Normalization pipeline

Scripts (in `rugby_data/scripts/`, run in this order):
1. `normalize_matches.py` — builds `team_name_map.csv`, `matches_normalized.csv`,
   `data_conflicts.csv` from 6 match-level sources (transientlunatic, kaggle/lylebegbie,
   kaggle/six-nations, rugby-elo match_data, rugby-elo investec, rugbypy team_stats).
2. `normalize_players.py` — builds `players_stats_normalized.csv` and
   `players_biographical.csv`.
3. `normalize_teams.py` — builds `teams_stats_normalized.csv` and `teams_elo_ratings.csv`.
4. `normalize_competitions.py` — builds `competitions.csv`.
5. `process_remaining_kaggle.py` — six-nations-historical sheets, RugbyStats ratings,
   sample-world-rugby union filter.

**Team-name mapping approach** (`team_name_map.csv`, 470 raw-name/source pairs logged): exact
match against the canonical 1,082-name set first; then a small manually-curated alias table
(`United States→USA`, `NewZealand→New Zealand`, `SouthAfrica→South Africa`,
`British&Irish Lions→British & Irish Lions`); then a generic clean (trim whitespace, collapse
internal whitespace, underscore→space) + `.title()` fallback (this alone resolves all-caps
names like `ENGLAND`→`England`). **Anything still unresolved is left unmapped and flagged**
(108 of 470 raw names) rather than fuzzy-guessed, per the spec's explicit instruction not to
guess. Unmapped names are overwhelmingly genuine gaps versus the canonical dataset: lower-tier
English/French/South African clubs not in `fixtures.csv` (Hartpury, Jersey Reds, Nottingham
Rugby, Griffons, Boland Cavaliers, ...), 3-letter country codes from a squads file (COL, PER,
JAP), and women's/7s/U20 team variants that are legitimately out of scope for the canonical
men's-XV senior dataset.

**Match key:** `(iso_date, Home_Team, Away_Team)` checked in both team orders (so a source
that swaps home/away for the same fixture is still recognized as a duplicate, not a new
match). Score comparison is numeric (`float(a) != float(b)`), not string-based — an early bug
compared score reprs as strings and produced ~11,000 false "conflicts" purely from `20` vs
`20.0` formatting differences between int- and float-typed columns; fixed before finalizing.

**Results:** `matches_normalized.csv` — **2,605 new candidate matches**, deduplicated across
all 6 sources (i.e. a match appearing in two new sources with agreeing scores is only listed
once). `data_conflicts.csv` — **98 conflicts** logged for manual review: 56 where a new source
disagrees with canonical `fixtures.csv` on score for what looks like the same match, 30 where
that mismatch only appears after swapping home/away, and 12 disagreements between two new
sources on the same not-yet-canonical match. None of these were auto-resolved.

---

## 5. Deliverables (all under `rugby_data/processed/`)

| File | Rows | Description |
|---|---|---|
| `matches_normalized.csv` | 2,605 | New match candidates, canonical schema (`Year,Home_Team,Home_Score,Away_Score,Away_Team,Date`) + `source`,`retrieved_at`. Deduplicated against `fixtures.csv` and across sources. Ready for manual review before appending. |
| `team_name_map.csv` | 470 | `raw_name, source, canonical_name, match_type` for every raw team name encountered across all new sources. |
| `data_conflicts.csv` | 98 | Score/date disagreements — canonical-vs-new and new-vs-new. |
| `players_stats_normalized.csv` | 1,091,791 | `player_id, player_name, team, date, competition, stat_name, stat_value, source, retrieved_at` (+ `date_is_season_only` flag where only a season/year was available). Combines rugbypy per-match stats (449,416 events, full 5,276-player run), transientlunatic scoring events (135,875), and Kaggle its-rugby-player-data (506,500). |
| `players_biographical.csv` | 13,338 | Career-level bio (debut year, career W/L/D, birthplace) from Rugby-Wanderers, not melted (doesn't fit the per-match stat schema). |
| `teams_stats_normalized.csv` | 17,133 | Per-match team advanced stats (rugbypy), long format. |
| `teams_elo_ratings.csv` | 43 | Static Elo snapshot (15 nations + 28 Investec clubs), Nov 2025, from dirknbr/rugby-elo. |
| `rankings_mens_long.csv` | 35,640 | World Rugby men's rankings, weekly, 2003-10-06 to 2026-07-06, tidy long format. |
| `competitions.csv` | 182 | Competition metadata not already in `match_meta.csv` (rugbypy registry + transientlunatic season/competition coverage counts). |
| `six_nations_historical/*.csv` | 12 files | Squads, trophies, individual records, coach/ranking history (Kaggle). |
| `six_nations_union_performance_ratings.csv` | 108 | Union-strength rating per Six Nations union per year, 2003–2020. |
| `sample_world_rugby_union_odds.csv` | 76 | Union-only rows (league dropped) from the Kaggle "sample world rugby" odds dataset. |

Raw pulls live under `rugby_data/raw/` (mostly gitignored — see below) and are reproducible
via the scripts/commands documented in each source's section above.

---

## Git / repo hygiene

- `.gitignore` extended to exclude: `rugby_data_venv/`; the three git-cloned raw source repos
  (`raw/transientlunatic/`, `raw/rugby-elo/`, `raw/rugby-wanderers/` — each has its own nested
  `.git` that must never become a subdirectory of this repo's history); `raw/kaggle/*/` (large,
  reproducible via `_fetch_kaggle.py`); `raw/rugbypy/*.csv` (large, reproducible via
  `fetch_registries.py` / `fetch_team_stats.py` / `fetch_player_stats.py`). Small conversion
  scripts under `raw/` (e.g. `_convert_to_csv.py`, `_fetch_kaggle.py`) are NOT ignored — they're
  the reproducibility path and cost nothing to keep.
- Everything under `rugby_data/processed/`, `rugby_data/scripts/`, `rugby_data/logs/`, and this
  `MANIFEST.md` is tracked — these are the actual value-add deliverables and are cheap enough
  to commit directly (largest is `players_stats_normalized.csv`).
- No existing file (`fixtures.csv`, `results.csv`, `match_meta.csv`, or anything else in
  `ELOR/`, `Betting Model/`, etc.) was modified by this collection run.

## Known limitations / honest gaps

- `players_stats_normalized.csv`'s `team_name_map.csv` entries retain original whitespace
  variants as separate raw-name rows (e.g. `"Jersey Reds"` vs `" Jersey Reds"` logged as two
  rows) even though both clean/normalize identically — cosmetic duplication in the map, not a
  correctness issue (both correctly land on the same unmapped/mapped outcome).
- `rugbypy`'s team-level scores (`team_stats_all.csv`) don't label home/away, so "home" is a
  convention guess in `matches_normalized.csv`/`teams_stats_normalized.csv`; the dedup logic
  checks both team orders against canonical so this doesn't silently create duplicates, but a
  human reviewing `matches_normalized.csv` rows sourced from rugbypy should treat "Home_Team"
  loosely for that source.
- Six Nations "All player stats" and related Kaggle sheets are aggregate/career-level and were
  kept in their native wide shape rather than forced into the long `stat_name/stat_value`
  schema — see `six_nations_historical/all_player_stats.csv` directly if you need those fields.
