# Undefeated XV

A rugby "spin the wheel" roster game: hit spin, land on a random real nation + World
Cup year, pick a real player from that squad to fill an open position. Repeat until
your XV of 10 is full — then see if it can go unbeaten. In the spirit of
[82-0.com](https://www.82-0.com/) (NBA), [UndefeatedXI.com](https://www.undefeatedxi.com/)
(soccer), and [ncaaf-perfect-team.com](https://ncaaf-perfect-team.com/) (college football).

## Play it

Static site, no build step. Needs a local server (not a `file://` double-click) because
it `fetch()`s JSON from `data/`:

```
cd "Undefeated XV"
python -m http.server 8000
# open http://localhost:8000
```

## How it works

The draft screen is two panes: **pick on the left, squad on the right** (like the
reference games above), always visible side by side on a wide screen and stacked
on a phone.

1. **Fill 10 positions**: Prop, Hooker, Lock, Flanker, Number 8, Scrum-half,
   Fly-half, Centre, Wing, Fullback. (No separate Tighthead slot — full-tournament
   Wikipedia squad lists essentially never distinguish loosehead from tighthead,
   unlike a single matchday XV, so that split isn't something the data can support.)
2. **Spin — three ways.** *Respin all* lands on a completely random real nation +
   World Cup squad. Once you've landed somewhere, *Change date* keeps the same
   nation but rerolls the year; *Change team* keeps the same year but rerolls the
   nation. No limit on any of them.
3. **Pick a player.** Choose anyone from the landed squad who still has an open
   slot in your XV — the squad stays on screen so you can grab more than one player
   from it before spinning again. Repeat until all 10 are filled.
4. **Chemistry.** Same-nation picks link up. Players who were literally on the same
   World Cup squad link up harder — the actual 2003 England back line is stronger
   together than five different Englishmen from five different decades.
5. **Pick a mode:**
   - **Test Campaign** — 14 matches against real nations seeded by their actual
     current Elo. Plays out in full regardless of losses; what matters is your
     final record, not staying unbeaten.
   - **Rugby World Cup 2027** — a real run through the real draw. Your XV drops
     into one of the 6 real pools (Australia, first-ever 24-team/6-pool format),
     replacing one of its 4 real teams. The other 3 real teams' pool matches, and
     all 5 other pools, are simulated too, so who tops each pool — and therefore
     who you actually meet — comes out of the same round-robin process a real
     World Cup uses. Advance on real pool position (top 2, or one of the best 4
     third-place teams across all 6 pools), then a real Round of 16 → Quarterfinal
     → Semifinal → Final bracket, using World Rugby's own confirmed crossover
     rule. One loss ends the run.
   - **History Mode** — same idea, pointed at history. Pick a real past World Cup,
     and your XV drops into one of that year's real pools, replacing one real
     team. Everything past your own matches is real: once your finishing position
     in the pool is known, you inherit whichever real team finished there
     historically, and play out their actual QF/SF/Final path — real opponents
     every step (you could land in France's brutal 2023 pool and end up facing
     New Zealand in the quarters, exactly like the real thing). One loss ends the
     run, and every match uses that nation's real Elo as it stood right before
     that specific tournament, not today's rating.

## Where the ratings come from

Nothing here is invented. `data/players_ratings.csv` is a flat, spot-checkable
export of every player + rating + component breakdown — check it before trusting
any specific name. Built by `data/build_squads_final.py` in two stages:

**Stage 1 — a raw, uncapped score per player**, same three signals for every
player, modern or historical:
- **Production** — real computed match-impact rating (0-100ish) from your own
  [`Player Impact Model`](../Player%20Impact%20Model), for the ~360 players whose
  career overlaps 2018-2025 and who show up in a World Cup squad. Zero if no real
  data exists for them — never backfilled or guessed.
- **Achievements** (all uncapped, additive — a player who stacks several keeps
  separating further at the top) — every point traces to a real, sourced signal:
  - 10 pts per World Cup actually won (derived from squad membership + a
    hardcoded winners table, so it's complete for every player automatically).
  - World Cup knockout runs that fell short of winning it all: 3 pts for a
    quarterfinal, 6 for a semifinal, 8 for a losing final (the best result
    counts, not additive — a year a nation actually WON is already fully
    credited via the 10-pt win bonus above instead). First pass here wrongly
    assumed the 8 "traditional" nations (New Zealand, South Africa, England,
    Australia, France, Wales, Ireland, Scotland) all reach the QF as a
    matter of course and excluded all of them outright — an unverified
    guess. Checking the real per-nation, per-year record against Wikipedia
    showed that's only true for 5 (New Zealand/South Africa/France 100%,
    England/Australia 90% QF-or-better rate), while Ireland (80%), Scotland
    (70%), Wales (70%) — and especially their SF-or-better rates (Wales 30%,
    Scotland 10%, Ireland 0% ever, in 10 attempts) — are clearly not
    automatic, and excluding them put Wales/Ireland/Scotland's averages
    ABOVE France/Australia despite Ireland never reaching a semifinal and
    France having lost 3 finals. The actual fix credits every nation's real
    result (`RWC_KNOCKOUT_RUNS`), capped at the single best result per player
    (`RWC_KNOCKOUT_CAP`) so no career — dominant nation or not — stacks
    unlimited credit. Confirmed this genuinely can't help Italy — they've
    never reached a World Cup quarterfinal in 10 attempts (1987-2023); their
    closest call was a three-way tie on wins in 1987, broken by tries
    scored, not by result.
  - 12 pts per World Rugby Player of the Year win, 4 pts per POTY *nomination*
    (one of ~3-6 finalists worldwide that year — real recognition for players who
    were repeatedly world-class but never won outright, like Brian O'Driscoll or
    David Pocock). Complete hardcoded table, 2001-2025 (`POTY_TABLE`).
  - 8 pts per World Rugby Hall of Fame induction (`legends_raw.json`).
  - 10 pts for the 2003 Rugby World Cup's officially-published "team of the
    Tournament" (the only World-Cup-specific one that's genuinely real — every
    other tournament either has none, or only competing unofficial media picks
    that disagree with each other; verified directly against archived official
    tournament sites, not just Wikipedia, after an earlier pass wrongly credited
    2015 for what turned out to be a fantasy-sports product with the same name).
  - 6 pts per year named to World Rugby's real **annual** "Dream Team of the
    Year" (2021-2025 only — confirmed as the years the award has existed).
  - 4 pts per World Cup captained.
  - 4 pts per British & Irish Lions tour selected (1977-2021) — one of
    rugby's most selective honors, ~35-40 players every 4 years, but halved
    from an initial 8 since (unlike every other source here) it's not just
    rarer for most nations, it's categorically unearnable by 22 of the 26 —
    Lions squads draw only from England/Ireland/Scotland/Wales. At full
    weight it was the single biggest reason England (highest Lions coverage
    of any nation, 43% of their roster) edged out South Africa (0%, not
    eligible at all) despite South Africa having won 3x as many World Cups.
  - 10 pts per category (most-capped / top try-scorer / top point-scorer) for
    being a nation's own all-time record holder — exists specifically so a Tier
    2/3 nation's genuine best-ever player can separate from the rest of their
    squad without competing against Tier 1 nations' much larger talent pools on
    a global leaderboard. Covers all 26 nations in the game (Zimbabwe and Ivory
    Coast have no Wikipedia-tracked records at all — a real, confirmed gap, not
    a research shortfall).
  - 5 pts per individual Rugby World Cup record held (career, single-tournament,
    or single-match — from Wikipedia's "Records and statistics" page).
  - A small, rank-tiered bonus (6/3/1.5 pts for top-10/30/60) for appearing on
    Wikipedia's real all-time Test try- or point-scoring leaderboards.
    Deliberately kept small: these leaderboards are almost entirely backs by the
    nature of the sport, so a large flat bonus would inflate backs' scores
    relative to forwards, who have no equivalent leaderboard.
  - Points per regional title era won, split into two tiers since "won Six
    Nations" and "won Rugby Europe" aren't the same signal — one means
    beating England/France/Ireland at their best most years, the other
    usually means beating Romania/Spain/Portugal:
    - **Dynasty tier** (Six Nations Championship, Rugby Championship/Tri
      Nations) — 3 pts/era, capped at 2 eras/player (`DYNASTY_TITLE_POINTS`,
      `DYNASTY_TITLE_CAP`).
    - **Legacy tier** (Rugby Europe Championship, Pacific Nations Cup, Rugby
      Africa Cup, South American Championship) — 1 pt/era, capped at 1
      era/player (`LEGACY_TITLE_POINTS`, `LEGACY_TITLE_CAP`).

    Attribution for both is by nation + a player's own RWC-active years
    overlapping the title period (±1 year) — a real but *approximate* signal,
    since we only have RWC squad lists, not separate rosters for these
    competitions, unlike every other source here which matches an exact
    roster. Consecutive winning years are merged into one credited era first
    (a nation that wins 6 years running is one sustained achievement, not 6
    independent ones).

    This went through three rounds of tuning, each caught by checking the
    actual average rating per nation, not just spot-checking individual
    players:
    1. Adding Six Nations/Rugby Championship at a shared uncapped weight
       moved New Zealand's average rating +1.9 (one player +10) while every
       Tier 2/3 nation dropped -0.4 to -0.8 purely from the relative
       percentile squeeze (ranking is zero-sum within the achievement tier).
    2. Capping era count (even after halving the shared weight) still left
       Georgia and Uruguay's whole-roster average above several Tier 1
       nations (France, Ireland, Scotland, Wales) that have actually won
       World Cups — not from stacking, but because Rugby Europe/South
       American Championship have been so uncontested that the title
       credits nearly the entire roster (87% of Georgia's 116 players carry
       it, vs 33% of Scotland's 193). This predates the Six Nations
       addition; it just wasn't visible until checked at the nation level.
    3. The real fix was splitting the weight by how competitive each comp
       actually is, not capping harder. New Zealand's average still rises
       (76.0 → 78.4) reflecting genuine professional-era dominance without
       swamping the field, and France/Ireland now correctly sit above
       Georgia, whose average settles close to Scotland/Wales — a genuine
       three-way toss-up given Georgia has no World Cup pedigree to compete
       on but has been utterly dominant regionally for two decades.
- **Longevity** — a small credit for career length (World Cup squad appearances +
  caps), capped (`LONGEVITY_CAP = 18` raw points) so it can meaningfully separate a
  genuine long-serving Tier 2 international from bench fillers on the same squad,
  without ever letting durability alone rival a trophy-backed legend. Earlier,
  uncapped version let a zero-honors, high-caps player (a Georgian prop with 116
  caps and no individual awards) rate an 89 — nearly level with real greats.
  Capped, and now with the achievement sources above layered on top, that same
  player rates 87 (up from a flat 81 immediately after the cap alone): still well
  below genuine trophy-backed legends like Richie McCaw (98), but no longer
  indistinguishable from every other zero-achievement player on his own squad.

**Stage 2 — the raw score becomes a rating via percentile rank, mapped through the
inverse normal CDF onto a bell curve** (mean ~73, floor 50, ceiling 98), **ranked
separately within each of the two `rating_source` tiers** (players with real 2018+
match data vs. achievement/longevity-only players) before both tiers are mapped
onto the identical target curve. This is what actually shapes the 50-98 spread with
most players in the upper 60s/70s/low 80s — a pure additive formula couldn't do
this without either capping longevity so low that ~90% of real, legitimately elite
players (every one of them made an actual World Cup squad) bunch up near the floor,
or weighting longevity high enough to spread them out at the cost of rewarding pure
participation again. Percentile ranking sidesteps that tradeoff: rank is still
earned entirely from the three real signals above, only the final number's *shape*
is a fixed statistical transform, not a per-player choice.

Ranking separately by tier exists because the two signal types aren't
comparable on a shared raw scale: production-tier scores (real match data) run
much higher than achievement-tier scores (awards/longevity only), so a single
combined ranking left every pre-2018 player structurally capped below every
post-2018 player regardless of quality — a 1987 legend and a 2019 depth player
were never on equal footing. A "de-trend by year cohort" fix was tried and
discarded: it barely closed the gap (it was the wrong lever — the gap was
between *tiers*, not between individual years) and, combined with
`LONGEVITY_CAP`, it caused rank inversions among players tied at the cap by
pulling them apart based on which specific World Cup years they happened to
appear in rather than anything real. Ranking each tier separately against the
same target curve closes the gap directly: post- and pre-2018 mean ratings are
identical (~73) with no such artifacts.

The rest of the pipeline (run in this order):

**1. `build_modern_players.py`** — pulls ~625 players (2018-2025) from your own
Player Impact Model's `player_reconciled_rating.csv` (real SPM/RAPM ratings from
real tracked matches), scaled by percentile within position. Only players capped
by a Tier 1 nation are included, so every modern player has a nation for chemistry.

**2. `build_squads_final.py`** — the main merge, described above. Also loads
`data/rwc_squads/{year}.json` for all 10 World Cups (1987-2023), one file per
tournament, each containing every competing nation's full squad pulled from
Wikipedia's official squad-list pages (name, position, caps at tournament —
research-agent-collected, not invented). Normalizes Wikipedia's varied position
wording (e.g. NZ's "Half-back"/"First five-eighth", abbreviated codes, "Loose
forward") into the 10 game slots. Also applies `IDENTITY_SPLITS`: dedup is by
(name, nation), which merges two different real people who share both — found
by looking for career caps that *decrease* between tournaments or position
jumps no real player makes (e.g. scrum-half to lock), then confirmed against
real career history. Six confirmed cases are split as of this writing (two
Richard Hills, two Jonathan Davieses, etc.) — this is a floor from two targeted
heuristics, not an exhaustive audit of all ~3,900 players. Outputs:
- `players_master.json` — ~3,915 unique players, one row each, with every position
  they're eligible for, every World Cup they appeared in, and the rating breakdown.
- `team_eras.json` — 188 browsable (nation, year) squads for the spin mechanic.
- `players_ratings.csv` — flat export for review.

`build_squads_final.py` also loads several research-agent-compiled achievement
sources (each with its own `load_*` function — see the module docstring for the
full list and sourcing): `captains_raw_*.json`, `lions_squads_raw.json`,
`try_point_leaders_raw.json`, `rwc_records_raw.json`,
`nation_records_pacific_asia.json` / `nation_records_europe_americas.json` /
`nation_records_tier1.json`, `regional_titles_raw.json`, `dream_team_raw.json`,
and `annual_dream_team_raw.json`.

## Known limitations (be honest about these)

- **2023's Wikipedia squad table doesn't split Flanker from Number 8** — it just
  says "Back row"/"Loose forward". Those players are made pickable under *both*
  slots rather than guessed into one or dropped. A few other tournaments have
  similar generic labels for a handful of players.
- **Position is whatever Wikipedia's squad table said for that specific tournament**,
  which occasionally differs from a player's better-known position (one 1987 French
  flanker is squad-listed as fly-half, for instance) — kept faithful to the source
  rather than corrected from general knowledge.
- **Dedup is by (name, nation)** across tournaments — a same-named, same-nation
  player across different eras can merge into one incorrect identity. Six confirmed
  cases are manually split (`IDENTITY_SPLITS` in `build_squads_final.py`), found by
  two heuristics (impossible caps trajectories, implausible position jumps) — a
  floor, not a guarantee there are no more among the other ~3,900 players.
- **Squad sizes vary** (24-39 depending on tournament and whether Wikipedia's table
  includes in-tournament injury replacements) — this is faithful to the source, not
  a parsing artifact.
- **Player of the Year credit is complete 2001-2025**, winners and nominees, from
  a hardcoded table transcribed from World Rugby's own award history (2020
  genuinely had no award — COVID-disrupted season, not a data gap).
- **History Mode uses real point-in-time Elo.** Every opponent's rating is that
  nation's actual Elo right before THAT specific tournament kicked off (from your
  own [`ELOR/data/output/elo_history.csv`](../ELOR) full time series, extracted
  per-tournament by `build_historical_elo.py` into `data/historical_elo.json`) —
  1991 Western Samoa is judged as 1991 Western Samoa, not as whatever they rate
  today. A handful of nations have no Elo history before their tournament (mainly
  Ivory Coast, and Georgia/Namibia/Russia specifically for 1987) and fall back to
  a conservative flat 1350.
- **History Mode's bracket tracing has one approximation: 1999.** That tournament
  used 5 pools of 4 with pool winners going straight through and runners-up
  needing to win an extra play-off round (not modeled here) to reach the real
  quarterfinal — approximated as "only the pool winner is guaranteed to advance."
  Every other year (1987-1995, 2003-2023) is the standard top-2-per-pool format,
  traced exactly.
- **Rugby World Cup 2027's Round of 16 pairing rule is World Rugby's own
  confirmed format** (pool winners cross with a different pool's third-placed
  team; runners-up cross similarly — see `main.js`'s `simulateRealWorldCup2027`
  for the exact mapping and sourcing). World Rugby also publishes a permutation
  table for the case where a "non-designed" pool's third qualifies instead of the
  one a slot was built for; that table wasn't publicly retrievable when this was
  built, so an equivalent-but-not-guaranteed-identical fallback fills the slot
  instead. The Quarterfinal/Semifinal/Final bracket tree beyond the Round of 16
  isn't publicly detailed yet either (only venues/dates are confirmed), so R16
  winners are paired in a standard seeded tree — provisional, best available
  until World Rugby publishes the actual fixture schedule.
- **Achievement credit still skews slightly toward backs**, despite the
  try/point-leader bonus being deliberately small and rank-tiered rather than
  proportional to raw stats. Achievement-tier fly-halves average 4.3 raw
  achievement points vs. 2.2 for props — traced almost entirely to the
  try/point leaderboard bonus and the "top tries"/"top points" nation-record
  categories (both structurally back-only signals in real rugby); captaincy,
  Lions selection, RWC wins, POTY, HOF, Dream Teams, and regional titles are
  all evenly spread across positions.
- **Recent World Cup debutants (2019, 2023) score lower on the achievement
  side** — captaincy, Lions selection, nation records, and Hall of Fame
  induction all require career time to accumulate, and these are players
  still early in careers that haven't finished unfolding yet. Not a data gap,
  just an unavoidable fact about players whose story isn't over.
- **Six Nations / Rugby Championship credit is title-only, not roster-based.**
  Like every other regional-title source, attribution is by nation + a
  player's own RWC-active years overlapping the title period (±1 year) — real
  squad rosters for these competitions outside the RWC cycle don't exist in
  this project, so a player can't be excluded even if they specifically
  weren't part of that year's actual title-winning squad. Capped at 2 eras
  per player (see above) specifically to keep this approximation from
  compounding into an outsized advantage for the handful of nations that
  actually contest these two competitions.
- **Regional-title credit needs real roster overlap to help.** Zimbabwe's only
  RWC appearances (1987, 1991) predate their 2012 Rugby Africa Cup win by two
  decades — different generation of players, so correctly zero credit, not a
  bug. Same for Chile (2023 RWC debut, 8 years after their 2015 title).
- **Italy genuinely has one of the weakest trophy cases in the game, and
  there's no defensible fix for it.** Zero Six Nations titles ever (member
  since 2000), zero World Cup quarterfinals in 10 attempts (1987-2023, the
  closest being a three-way tie on wins broken by tries in 1987), no Hall of
  Fame inductees, no Lions eligibility. Verified this isn't a research gap —
  it's an accurate reflection of a genuinely modest international history.
- **Longevity and achievements are independent axes and don't always agree.**
  Wales has a clearly stronger trophy case than Scotland (more Six Nations
  titles/Grand Slams — regional-title coverage 66% of their roster vs
  Scotland's 33%, nearly double the Lions rate too), which shows up exactly
  as expected in their achievement scores. But Wales's average WC-squad
  member has a shorter individual career footprint in this dataset (more
  single-tournament/lower-cap squad members, avg longevity 10.1 vs
  Scotland's 11.1) — a real difference in roster churn across their 10 World
  Cup squads, not a data error (caps are known for 95%+ of both nations'
  rosters). The two effects happen to roughly cancel for this specific pair,
  landing their final averages within 0.1 of each other.

## Rebuilding the data

```
cd "Undefeated XV/data"
python build_modern_players.py    # re-pull from Player Impact Model CSVs
python build_squads_final.py      # merge rwc_squads/ + modern + honors -> final files
python build_historical_elo.py    # ELOR/elo_history.csv -> historical_elo.json (per-tournament Elo)
python build_rwc_history.py       # rwc_results/ -> rwc_history.json (real pools + bracket results)
python build_rwc2027.py           # real 2027 draw + Elo -> rwc2027.json
```

`rwc_squads/{year}.json`, `rwc_results/results_*.json`, and `legends_raw.json`
are themselves research-agent output, not auto-generated from a script — edit
them directly to add or correct entries.

## Files

| File | Purpose |
|---|---|
| `index.html` / `style.css` / `main.js` | The game (spin mechanic, chemistry, campaign sim, 3 modes) |
| `data/players_master.json` | Final unique-player pool the game loads |
| `data/team_eras.json` | Browsable nation+year squads for the spin mechanic |
| `data/opponents.json` | Test Campaign opponent nations + Elo |
| `data/rwc_history.json` | Real pool compositions + real knockout results, 1987-2023 (built by `build_rwc_history.py`), used by History Mode |
| `data/historical_elo.json` | Each nation's real Elo right before each RWC (built by `build_historical_elo.py`) |
| `data/rwc2027.json` | The real 2027 Rugby World Cup pool draw (built by `build_rwc2027.py`) |
| `data/players_ratings.csv` | Flat, human-readable ratings + breakdown for review |
| `data/rwc_squads/{year}.json` | Raw World Cup squad pulls, 1987-2023 |
| `data/rwc_results/results_*.json` | Raw pool standings + knockout results, 1987-2023 |
| `data/legends_raw.json` | Raw sourced achievements (HOF) for pre-2018 legends |
| `data/build_*.py` | Data pipeline scripts (see above) |
