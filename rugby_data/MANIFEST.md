# Rugby Union Data Collection — MANIFEST

Collection run: 2026-07-11. Working root: `rugby_data/` inside the `Rugby_Work` git repo.
Python venv: `rugby_data_venv/` (not tracked in git — recreate with
`python -m venv rugby_data_venv` then `pip install pandas requests beautifulsoup4 lxml pyyaml
kagglehub openpyxl rugbypy`).

Scope reminder: rugby **union** only. Rugby league rows encountered in mixed-sport
sources were filtered out during processing (see `sample_world_rugby_union_odds.csv`).

**Path note (2026-07-13):** `ELOR/` was reorganized after this collection ran. Every
`ELOR/Datasets/...` path below is historical narrative, accurate as of the 2026-07-11 run —
the canonical fixtures file is now at `ELOR/data/input/fixtures.csv`, and the four
backup/superseded snapshots (`rugby_data_github.csv`, `fixtures_api.csv`, `fixtures_backup.csv`,
`fixtures_pre_github_merge.csv`, `results.csv`) moved to `ELOR/archive/datasets_backups/`.
`rugby_data/scripts/_team_normalizer.py` and `normalize_matches.py` were updated to the new
path; this document's prose below is left as-is for the historical record.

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

---

## 6. Follow-up pass (2026-07-11, second session) — EPCR Historical Stats Archive

`robots.txt` at `historical-stats.epcrugby.com/robots.txt` was checked first: `Disallow:` is
empty for `User-agent: *` (only `/wp/wp-admin/` is disallowed, which was never touched) —
unrestricted. Proceeded.

**Site structure, reverse-engineered:** the fixtures-and-results pages
(`/champions-cup/matches/fixtures-and-results/`, `/challenge-cup/matches/fixtures-and-results/`)
don't server-render match data directly — the season `<select>` dropdown fires a client-side
JSONP request against a separate widget host (`livewidgets.sotic.net`) whenever it changes,
passing a base64-encoded `&CompId=<season_id>` params string. Found this by reading the theme's
own `wp-content/themes/epcr/assets/js/widget-reloader.js` and
`cdn.soticservers.net/libs/jquery-soticwidgets/1.2.1/jquery.soticwidgets.min.js` (both served
in plain JS, no build step to reverse). Replicated the request directly with `requests` —
`https://livewidgets.sotic.net/epcr/en/<widget_admin_id>?params=<base64("&CompId=<id>")>` —
one call per (competition, season), 1.5s delay between calls, no headless browser needed.
Widget admin IDs: Champions Cup `5a0afd908c27e0bf197b23c6`, Challenge Cup
`5a2024ce7fbfa124007b2436`. Season-id lists (30 Champions Cup seasons 1995-96..2024-25, 29
Challenge Cup seasons 1996-97..2024-25) were scraped once from each page's `<option>` list and
hardcoded into `raw/epcr/fetch_epcr.py` (they only gain one new value per year going forward).

**Pulled:** `raw/epcr/fetch_epcr.py` (fetch) + `raw/epcr/parse_epcr.py` (parse). 59 raw JSON
files saved to `raw/epcr/champions_cup/<season>.json` and `raw/epcr/challenge_cup/<season>.json`
(~24MB total — gitignored, reproducible via `fetch_epcr.py`; the two scripts themselves stay
tracked). Each fixture element carries `data-status` (`Res`=result, `Fix`=upcoming, `Live`=in
progress at whatever moment EPCR's own cache last generated it, `Can`=cancelled). Across all
59 pages: 3,996 `Res`, 40 `Can`, 6 `Fix`, 2 `Live` (the 2 `Live` rows are inside the already-
finished 2024-25 season — an artifact of EPCR's own data, not our scrape, since fetching in
2026 for a season that ended in 2025 should show every match as `Res`; logged, not "fixed").

**Parsed** (`processed/epcr_matches.csv`, intermediate — analogous to
`transientlunatic_matches.csv`): only `status=="Res"` rows with two parseable integer scores
kept — **3,995 match results** (1 `Res` row had an unparseable/missing score, dropped).
Champions Cup: 2,067 rows. Challenge Cup: 1,928 rows. Date range: 1995-10-31 to 2025-04-13.

**Ran through the existing dedup/matching pipeline** — extended `normalize_matches.py` (not a
separate companion script; the existing loader-list pattern made this a clean fit) with two new
loaders, `load_epcr_champions_cup()` and `load_epcr_challenge_cup()`, each reading
`epcr_matches.csv` filtered to its competition and each keeping its own fixed source label (so
per-source stats/logging stay attributable — a single combined loader would have mis-attributed
every row to whichever competition happened to sort first). Re-running the full script
reproduced byte-identical output for all 6 pre-existing sources (all their raw inputs are still
on disk, so this is deterministic) and appended EPCR on top:

| Source | Total rows | Matched existing (canonical) | New candidates | Conflicts vs canonical | Dropped (unmapped team) |
|---|---|---|---|---|---|
| historical-stats.epcrugby.com (champions-cup) | 2,067 | 195 | 1,387 | 0 | 485 |
| historical-stats.epcrugby.com (challenge-cup) | 1,928 | 17 | 1,005 | 0 | 906 |

Zero score conflicts against canonical `fixtures.csv` for either competition — where EPCR
matches were already in `fixtures.csv`, the scores agreed. The overwhelming majority of EPCR
rows are genuinely new coverage (`fixtures.csv` doesn't track Champions/Challenge Cup club
matches in depth, same finding as the `dirknbr/rugby-elo` investec file in section 1D).

**Combined outputs after this run** (`matches_normalized.csv` **4,846** new candidates, up from
2,605 — of the 2,392 raw EPCR new-candidate rows, 151 were deduped away as already reported by
another new source, e.g. `rugby-elo`'s `investec_20251102.csv`, leaving **2,241** EPCR rows in
the final file; `data_conflicts.csv` **101**, up from 98 — 3 new conflicts, all
`score_mismatch_between_new_sources` i.e. EPCR disagreeing with another new-source pull on the
same not-yet-canonical match, not a canonical-vs-EPCR disagreement; `team_name_map.csv` **739**
raw-name/source pairs, up from 470 — 269 new EPCR pairs, 170 mapped (mostly exact matches on
still-current club names), 99 unmapped and logged rather than guessed: overwhelmingly old/
defunct/foreign-spelling club names not in the canonical set from the competition's early
years (Bourgoin, RC Toulon, Dinamo Bucharest, Farul Constanta, Petrarca Padova, Rugby Calvisano,
Bristol Shoguns, Orrell, Manchester Sale, Caledonia, "The Borders", several Rovigo/Prato/Parma
Italian-club name variants, etc. — see `team_name_map.csv` rows with `source` containing
`epcrugby` for the full list).

No blocks encountered, no ToS issue — straightforward JSONP replication once the widget
mechanism was found.

---

## 7. Follow-up pass (2026-07-11, second session) — SCORE Network URC player profiles

`robots.txt` at `data.scorenetwork.org/robots.txt` has no `Disallow` rules at all (just a
`Sitemap:` line) — unrestricted.

The target page (`https://data.scorenetwork.org/rugby/URC_players_profiles.html`) is a static
Quarto-rendered page (SCORE Sports Data Repository, author Phoebe Jones, published 2025-06-26).
It doesn't render the data into an HTML table itself — it links directly to a plain CSV,
`https://data.scorenetwork.org/data/rugby_player_profiles_2024-25.csv`, which was fetched with
a single `requests.get` (1.5s after the page fetch). Saved both to `raw/score_network/`
(`URC_players_profiles.html`, `rugby_player_profiles_2024-25.csv` — small enough to track
directly, not gitignored) via `raw/score_network/fetch_score_network.py`.

**723 rows, 7 columns** (`Name, Position, Age, Birthdate, Height, Weight, Team`), all 16 URC
clubs, 2024-25 season — matches prior research exactly. Team values in the raw CSV are
lowercase short club names (`connacht`, `lions`, `sharks`, ...); all 16 resolved to the
canonical team set via the existing `_team_normalizer.py` titlecase fallback with zero
unmapped (`connacht`→`Connacht`, `lions`→`Lions`, etc. — verified these bare names don't
collide with any other canonical entry, e.g. South Africa's franchise `Bulls`/`Sharks`/`Lions`/
`Stormers` bare names are each unambiguous single exact matches in `fixtures.csv`, distinct
from qualified variants like `Blue Bulls`/`Vodacom Bulls`/`Emirates Lions`). Some accented
names in the source render oddly in a plain-ASCII terminal (e.g. "Oisín" / "Eoin de Buitléar")
but are correctly stored as UTF-8 in the actual CSV bytes — verified at the byte level, not a
data or encoding bug in this pipeline.

Normalized via new script `scripts/normalize_score_network.py` →
`processed/urc_players_biographical_2024_25.csv` (**723 rows**): `Name, Team, Team_raw,
Team_match_type, Position, Age, Birthdate, Height_m, Weight_kg, source, retrieved_at` — overlaps
`players_biographical.csv`'s `Name/Team/Position/source/retrieved_at` columns directly; `Age`,
`Birthdate`, `Height_m`, `Weight_kg` are new fields this source adds that the existing file
doesn't have, kept as extra columns rather than dropped or forced into an unrelated schema.
Missing-value counts preserved as-is from source (7 rows missing `Age`, 27 missing
`Birthdate`, 2 missing `Height`/`Weight` — not fabricated). Unmapped-team log
(`processed/score_network_unmapped_teams.csv`) is empty — 0 of 16 clubs unmapped.

No blocks, no gaps. Straightforward pull.

---

## 8. Follow-up pass (2026-07-12) — RugbyPass per-player match stats: partial proof-of-concept

Attempted to rewrite the dead `jebbd/rrugby` R scraper (unmaintained since Jan 2021) in Python
against the current site, per the request to genuinely test whether this is still gettable.
`robots.txt` at `rugbypass.com/robots.txt` was checked first — narrow disallow rules that don't
cover anything touched here, explicitly allows ClaudeBot. Proceeded, 1.5-2s delay per request.

**What's confirmed working, live, right now:** the match-centre "Stats" tab is not a JSON blob
(no `__NEXT_DATA__`) — it's server-rendered, with per-stat-category data lazily fetched via a
plain unauthenticated POST (`https://www.rugbypass.com/live/<slug>/?g=<game_id>`, form data
`action=filter-players-stats&team=0&stat=<stat_id>`) that returns per-player HTML rows, no
cookies/nonce/auth required. Re-verified directly (not just taking the dev docstring's word for
it) against a known finished match (Leinster vs Toulon, Champions Cup semi-final, game id
948486): `completed_tackles` returned 42 real per-player rows correctly attributed to each team
(James Ryan 16, Caelan Doris 15, Charles Ollivon 15, ...). **The core stat-extraction mechanism
works.**

**What does NOT work reliably: finding match ids to feed it.** There's no plain results-listing
endpoint on this site (the competition fixtures page is a Vue app whose season-switch AJAX call
wasn't fully reverse-engineered — see script docstring for what was tried). The fallback
enumeration approach (crawl a handful of clubs' team profile pages for `/live/...` links, then
filter to Champions/Challenge Cup via each match's JSON-LD) is what the script
(`rugby_data/scripts/fetch_rugbypass_stats.py`) implements, and it worked when exercised
manually during development — but re-running the script end-to-end just now (2026-07-12)
enumerated **zero** candidate matches (`raw/rugbypass/rugbypass_matches_found.json` and
`rugbypass_player_stats_poc.json` are both empty arrays). Most likely cause: it's currently
off-season for the Champions Cup (final was in May), so club team pages no longer list any
recent Champions/Challenge Cup `/live/` links among their "last ~10-15 matches" — the
enumeration method is time-sensitive and not something to rely on for a real backfill as-is.

**Verdict:** genuinely partial. The hard part (extracting stats without auth or a headless
browser) is solved and verified. The easy-sounding part (getting a reliable list of match ids
for any given competition/season) is not — it needs either the Vue season-switch call properly
reverse-engineered, or a different match-discovery source entirely (e.g. cross-referencing
game ids against EPCR's own now-collected fixture list by date/teams, if RugbyPass ids can be
predicted or searched some other way). Not scaling this further until match discovery is
solved — flagging as a distinct follow-on problem rather than pretending this is
production-ready. `fetch_rugbypass_stats.py` is kept as the documented reference implementation
of the working stat-extraction call.

---

## 9. Follow-up pass (2026-07-12) — RugbyPass match discovery: solved

Section 8's open problem was finding match ids without depending on the (broken, off-season)
team-page crawl. Solved via `rugby_data/scripts/rugbypass_match_discovery.py`:

**Discovery method:** `rugbypass.com/robots.txt` points to `sitemapindex.xml` → `sitemap.xml`,
which lists ~24,400 URLs, ~2,400 of them `/live/<team-a>-vs-<team-b>/` **pairing** pages (one per
unique matchup ever tracked, not one per game — not time-sensitive the way the team-page crawl
was). Each pairing's companion `/live/<slug>/head-to-head/` page lists up to its last 5 meetings
with competition name, teams, score, date, and `?g=<game_id>` link, all in one page (no extra
per-match request). Candidate pairings were narrowed to the 24 clubs in the most recent EPCR
Champions Cup season already on file (section 6) mapped to their rugbypass slug tokens (sponsor
prefixes/long forms differ from a naive slugify — e.g. "Hollywoodbets Sharks" → `sharks`,
"Stade Rochelais" → `la-rochelle`; overrides documented in the script) — 242 of ~2,400 pairings
matched both-teams-in-set, each checked individually, nothing assumed from the candidate filter
alone.

**Result:** 330 unique Champions/Challenge Cup matches discovered (299 Investec Champions Cup,
31 Challenge Cup), 2016–2026.

**Validation caught something important:** ran a 3-match sample (spanning 2019/2022/2025)
through the existing `fetch_stat`/`scrape_match` pipeline to confirm real stats come back, not
just that ids exist. **Game ids come in two formats and only one has stats behind it.** Short
numeric ids (`943397`, `218104`, ...) return real per-player data as far back as tested (2016
confirmed reachable via the same id pattern, 2017/2018/2025 directly verified with live stat
pulls). Long date-encoded ids (`20191215110205`) return zero rows for every stat category — no
error, just empty — confirmed on two different 2019 matches. Checked across the full 330: **285
have a short id, 45 have a long id and are concentrated almost entirely in 2019–2020** (29 + 16
of the 45) — reads like a stats-provider migration gap specific to that window, not a general
problem with older matches.

**Usable coverage: 285 of 330 discovered matches (86%), continuous 2016–2026** aside from that
2019–2020 dip. Raw outputs: `raw/rugbypass/sitemap_live_slugs.json` (all ~2,400 pairing slugs,
reusable for other competitions later without re-fetching the sitemap),
`raw/rugbypass/rugbypass_champions_cup_matches.json` (the 330 matches, flagged by id length),
`raw/rugbypass/validation_sample_stats.json` (the 3-match validation pull, 274 stat rows from
the 2 matches that had a short id — the two long-id matches correctly returned 0).

**Not yet done (deliberately, next-step-not-this-pass):** bulk-pulling per-player stats for all
285 usable matches (only a 3-match validation sample was pulled, per the original brief's "small
batch to confirm it works" scope, not a full backfill), and repeating this same discovery method
for other competitions (Six Nations, URC, Top 14, etc. — the sitemap and head-to-head approach
should generalize, but the club-slug candidate list would need building per competition, and
each competition's own id-format-split behavior hasn't been checked).

---

## 10. Follow-up pass (2026-07-13) — Champions/Challenge Cup full backfill: complete

Bulk-pulled per-player stats for all 285 usable matches identified in section 9, via
`rugby_data/scripts/fetch_champions_challenge_cup_stats.py` (checkpointed every 20 matches,
resumable — needed it: the run was interrupted twice by unrelated session restarts and once by
transient connection resets, each time resumed cleanly from the checkpoint with zero data loss
or duplication).

**Result, all 285 accounted for:**
- **250 matches** returned real per-player stats — 67,175 (player, stat) rows, 1,899 unique
  players (name-keyed, no stable id — see below).
- **35 matches** had a short (usable-format) game id but still returned zero stats for every
  category. This refines section 9's short-id/long-id finding: having a short id is necessary
  but not sufficient for stats to exist — a further ~14% of the short-id set (35/285) has no
  stats behind it for reasons not investigated further this pass (could be lower-tier fixtures
  RugbyPass didn't track player stats for, or another provider-side gap). Logged to
  `raw/rugbypass/champions_challenge_cup_zero_stat_matches.json` rather than silently dropped.
- **0 unresolved errors** — 2 matches hit transient connection errors across the run's several
  resumptions, both succeeded on retry.

Normalized via `rugby_data/scripts/normalize_rugbypass_stats.py` into
`processed/rugbypass_player_match_stats.csv` (67,175 rows: `player_name, team, stat_name,
stat_value, match_slug, game_id, competition, date, source, retrieved_at`). Deliberately no
`player_id` column — RugbyPass's stats widget returns display names only, no stable per-player
identifier the way rugbypy's `player_registry.csv` has; fabricating one (e.g. hashing
team+name) would silently collide across seasons/transfers or same-named players, so this is
explicitly name-keyed only. 62,039 rows are Investec Champions Cup, 5,136 are Challenge Cup.
`normalize_rugbypass_stats.py` is written to also pick up Six Nations/URC/Top 14/Premiership raw
files once Task 2 (section 9's "not yet done") produces them, concatenating each competition's
own raw JSON in automatically.

---

## 11. Follow-up pass (2026-07-13 to 2026-07-18) — Task 2 complete: six more competitions

Extended the section 9/10 discovery-and-backfill method (sitemap → head-to-head pages → per-match
stats POST) to the six remaining competitions from the original scope update: Six Nations, Rugby
Championship, URC, Rugby World Cup, Top 14, Gallagher Premiership. Discovery + a validated sample
for all six ran in one pass via `rugby_data/scripts/rugbypass_discover_other_competitions.py
--validate`, producing `raw/rugbypass/other_competitions_discovery_summary.json`. Full backfill
then ran per competition via `rugby_data/scripts/fetch_other_competitions_stats.py <key>`
(same checkpoint/resume design as section 10), spread across several sessions — this run survived
**two unrelated session restarts** and a period where two orchestrating shell chains ended up
running in parallel (one launched manually, one left over from an earlier resumed agent turn;
resolved by identifying and stopping the duplicate — see below) with zero data loss or
corruption, because every write path re-checks "already fetched" before writing.

**Final discovery + backfill results, all six competitions:**

| Competition | Matches discovered | Usable (short id) | Backfilled (has stats) | Zero-stat | Rows |
|---|---|---|---|---|---|
| Six Nations | 66 | 66 | 65 | 1 | 17,944 |
| Rugby Championship | 26 | 26 | 25 | 1 | 7,083 |
| URC | 565 | 534 | 511 | 23 | 137,678 |
| Rugby World Cup | 17 | 14 | 14 | 0 | 3,754 |
| Top 14 | 412 | 412 | 409 | 3 | 112,576 |
| Gallagher Premiership | 221 | 221 | 220 | 1 | 61,620 |

All six confirmed the section-10 finding that a short-format game id is necessary but not
sufficient for stats to exist (a further handful of short-id matches per competition return zero
stats anyway) — logged as zero-stat per competition, not silently dropped, same convention as
Champions/Challenge Cup.

**Duplicate-orchestration incident:** partway through the URC/Rugby World Cup stage, two
independent shell processes were found running the identical backfill command simultaneously —
one from a manually-launched chained command, one an orphaned detached process from an earlier
agent turn that had continued running after that turn ended. Diagnosed via `git status`-style
process inspection (`Get-CimInstance Win32_Process`, checking `ParentProcessId` chains) rather
than assumption. **Verified no data corruption resulted** — every affected competition's raw JSON
was checked for duplicate `(game_id, player_name, stat_name)` keys immediately after and found
clean, because `fetch_other_competitions_stats.py`'s checkpoint design reads "already fetched"
state from disk before writing, which happened to make concurrent writers safe here even though
that wasn't a designed guarantee. One side-effect: killing a worker process mid-run (rather than
letting it exit cleanly) caused its un-guarded outer shell sequence to advance to the next
competition immediately, which is why Rugby World Cup and Top 14 briefly showed as "never
started" after Premiership had already made progress — not a data issue, just an out-of-order
resume that was corrected by explicitly re-running each skipped competition to completion
afterward.

**Genuine name collision found (not a scraping bug):** final duplicate check on the complete
Top 14 data found 5 duplicate `(game_id, player_name, stat_name)` keys, all for
`game_id=938559` (Bayonne vs Bordeaux, 2024-04-27) and `player_name="Tevita Tatafu"` — inspection
showed one row for each team with different stat values (e.g. `carries: 9` for Bordeaux's Tatafu
vs `carries: 4` for Bayonne's Tatafu in the same match). This is two different real players who
share an identical name, not a duplicate fetch — confirms the "no stable player ID, name-keyed
only" limitation already flagged in section 10 is a live, not just theoretical, data-quality
caveat. Left in the data as-is (both are real observations); no principled way to disambiguate
from name alone.

**Final combined `processed/rugbypass_player_match_stats.csv`: 407,830 rows, 1,494 unique
matches, 3,256 unique (name-keyed) players**, across all 8 competitions collected in this project
(Champions Cup, Challenge Cup, Six Nations, Rugby Championship, URC, Rugby World Cup, Top 14,
Gallagher Premiership). This is the complete dataset that feeds `Player Impact Model/` (see that
folder's own README for the modeling work built on top of this).
