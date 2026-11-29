"""
The master merge script for the "Team Era" version of Undefeated XV.

Inputs:
  - data/rwc_squads/{year}.json  x10 (1987-2023) — raw per-tournament squad
    pulls: every nation, every player, Wikipedia's own position wording,
    caps if listed. Produced by background research agents.
  - data/legends_raw.json — sourced Hall of Fame inductions, layered on top
    of squad membership for rating purposes. Its own "Rugby World Cup
    winner" and "Player of the Year" achievement entries are NOT used any
    more (see below) — both are now derived from complete authoritative
    sources instead of partial manual research.
  - data/modern_players.json — real computed ratings (2018-2025) from
    Player Impact Model, used as the PRODUCTION component below.
  - RWC_WINNERS (hardcoded, settled history) — which nation won each
    tournament, so "won the World Cup" can be computed for literally
    every player in a winning squad, modern or historical, rather than
    depending on whichever legends got individually researched.
  - POTY_TABLE (hardcoded, transcribed from Wikipedia's "World Rugby Men's
    15s Player of the Year" winners-and-nominees table) — every winner AND
    every nominee, 2001-2025. Complete and authoritative for this award, so
    it fully replaces legends_raw.json's partial POTY coverage. Nominees
    (one of ~3-6 finalists worldwide that year) get a smaller achievement
    credit than winners — a real, verifiable signal that was previously
    worth nothing at all for players who were world-class but never won it
    outright (Brian O'Driscoll, David Pocock, Owen Farrell, etc.).
  - data/captains_raw_*.json (3 files, 1987-2019) + each year's "(c)" marker
    for 2023 — real World Cup squad captains, research-agent-compiled from
    Wikipedia squad lists.
  - data/lions_squads_raw.json — real British & Irish Lions tour selections,
    1977-2021 (every tour overlapping our 1987-2023 player pool).
  - data/try_point_leaders_raw.json — Wikipedia's real all-time Test try and
    point scoring leaderboards (capped at Wikipedia's own list length: top
    ~60 tries, top ~41 points).
  - data/rwc_records_raw.json — real individual World Cup records (career,
    single-tournament, single-match) from Wikipedia's "Records and
    statistics of the Rugby World Cup".
  - data/nation_records_pacific_asia.json + data/nation_records_europe_americas.json
    — each nation's own all-time most-capped/top-try/top-point record
    holder. Exists specifically so a Tier 2/3 nation's genuine best-ever
    player can stand out without competing against Tier 1 nations' far
    larger talent pools on a global leaderboard.
  - data/regional_titles_raw.json — Rugby Europe Championship (+ FIRA
    Trophy/European Nations Cup predecessors), Pacific Nations Cup (+
    Pacific Rim/Tri-Nations predecessors), Africa Cup, South American
    Championship, Six Nations Championship (+ Five Nations predecessor),
    and Rugby Championship (+ Tri Nations predecessor) champions by year.
    Attributed to players by nation + overlapping RWC years (we don't have
    separate regional-competition squad lists, only RWC squads), so this
    one is a real but approximate signal, not an exact roster match like
    everything else here — weighted low accordingly, with era-merging
    keeping a long Six Nations/Rugby Championship dynasty (New Zealand,
    England) from stacking unbounded credit.
  - data/dream_team_raw.json — World Rugby's official post-tournament "Dream
    Team". Only 2015 has one; every other year either has none or only
    unofficial single-media-outlet picks that disagree with each other, so
    only 2015 is used (same standard applied to "Player of the Tournament,"
    which turned out not to be a real award at all and was dropped).

Outputs:
  - data/players_master.json — one row per unique (name, nation) player,
    with every tournament squad they appeared in, a rating, and the
    point breakdown behind it (see rating_breakdown).
  - data/team_eras.json — the browsable index: one entry per (nation, year)
    with its normalized 11-slot roster, for the spin-a-squad mechanic.
  - data/players_ratings.csv — flat export of players_master for review.

Two-stage rating:

  Stage 1 — RAW SCORE (just for ranking):
    raw = PRODUCTION   real match-impact rating (0-100ish), 0 if none exists
                        — uncapped, never backfilled or guessed
        + ACHIEVEMENTS 10 pts / World Cup actually won (derived from squad
                        membership + RWC_WINNERS, not manual research) +
                        12 pts / World Rugby Player of the Year + 8 pts /
                        Hall of Fame induction — uncapped, so multi-time
                        winners keep separating at the very top
        + LONGEVITY    3 pts / distinct World Cup squad + 0.3 pts / cap,
                        capped at LONGEVITY_CAP total — real credit for a
                        long career (a heavily-capped player with zero
                        honors clearly separates from a one-cap squad
                        filler), but capped so pure durability alone can't
                        reach "genuinely elite" — that's what achievements
                        are supposed to gate. An earlier uncapped version
                        let some 100+ cap, zero-honors players (Davit
                        Kacharava, Chris Paterson) rate within a couple of
                        points of era-defining legends like Brian
                        O'Driscoll, which wasn't defensible.

  Stage 2 — DISPLAY RATING: every player's raw score is turned into a
  percentile rank, ranked SEPARATELY within each rating_source tier
  (production vs achievement-only — see scores_to_ratings for why), then
  mapped through the inverse normal CDF onto a bell curve (mean ~73, most
  players in the upper 60s to low 80s, tails reaching down to 50 and up to
  ~98).

No rating is hand-picked; every point traces to a source file or a
hardcoded, verifiable historical fact (who won which World Cup), and the
percentile mapping is a fixed statistical transform, not a per-player choice.
"""
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

from scipy.stats import norm

BASE = Path(__file__).resolve().parent
SQUADS_DIR = BASE / "rwc_squads"
YEARS = [1987, 1991, 1995, 1999, 2003, 2007, 2011, 2015, 2019, 2023]

# Stage 1 raw-score weights
RWC_WINNER_POINTS = 10
# World Cup knockout runs that DIDN'T win the whole thing (a year a nation
# won is already fully credited via RWC_WINNER_POINTS, uncapped — these
# tiers are for the QF/SF/Final performances that fall short of that).
#
# First pass here wrongly assumed the 8 "traditional" nations (New Zealand,
# South Africa, England, Australia, France, Wales, Ireland, Scotland) all
# reach the QF almost every tournament and excluded all 8 outright — an
# unverified guess. A real per-nation, per-year check against Wikipedia's
# knockout-stage results (1987-2023, 10 tournaments each) showed that's only
# true for 5 of them (reached-QF-or-better rate: New Zealand/South
# Africa/France 100%, England/Australia 90%), while Ireland (80%), Scotland
# (70%), and Wales (70%) — and especially their reached-SF-or-better rates
# (Wales 30%, Scotland 10%, Ireland 0% ever) — are clearly NOT automatic.
# Excluding Wales/Scotland/Ireland while still crediting the true underdogs
# (Argentina, Fiji, Samoa, Canada, Japan) put Wales/Scotland/Ireland's
# averages ABOVE France and Australia despite Ireland never having reached a
# semifinal and France having lost 3 World Cup FINALS — an inversion at
# least as bad as the one this whole mechanism was built to fix.
#
# The actual fix: credit every nation's real non-winning result, tiered
# Final-lost > SF > QF, and let the per-player cap (RWC_KNOCKOUT_CAP) do the
# work of stopping any one long career — dominant nation or not — from
# stacking unlimited credit, rather than trying to pick which NATIONS get
# excluded wholesale.
RWC_QUARTERFINAL_POINTS = 3
RWC_SEMIFINAL_POINTS = 6
RWC_FINALIST_POINTS = 8  # reached the Final but lost — South Africa is 4-0 in finals, so has none of these
RWC_KNOCKOUT_CAP = 1  # best non-winning result per player, not stacked; Italy has zero of any tier in 10 attempts
KNOCKOUT_STAGE_POINTS = {"Final": RWC_FINALIST_POINTS, "SF": RWC_SEMIFINAL_POINTS, "QF": RWC_QUARTERFINAL_POINTS}
POTY_POINTS = 12
POTY_NOMINEE_POINTS = 4  # one of ~3-6 best players in the world that year, real signal
HOF_POINTS = 8
DREAM_TEAM_POINTS = 10  # 2003 only — the one genuinely officially-published RWC "team of the Tournament"
ANNUAL_DREAM_TEAM_POINTS = 6  # World Rugby's real annual Dream Team of the Year, 2021-2025, per year named
CAPTAIN_POINTS = 4  # per World Cup captained — real, but every squad has exactly one
# Halved from an initial 8 — Lions selection is real and one of rugby's most
# selective honors, but unlike every other achievement source here, it's
# categorically unearnable by 22 of the 26 nations in the game (Lions squads
# draw only from England/Ireland/Scotland/Wales), not just rarer for them.
# At full weight it was the single biggest reason England (highest Lions
# coverage of any nation, 43% of their roster) edged out South Africa
# (ineligible, 0%) despite South Africa having won 3x as many World Cups.
LIONS_POINTS = 4
# A nation's own all-time record holder (most caps / top tries / top points)
# — exists so a Tier 2/3 nation's genuine best-ever player can separate from
# the rest of their squad without needing to compete against Tier 1 nations'
# much larger talent pools on a global leaderboard.
NATION_RECORD_POINTS = 10
RWC_RECORD_POINTS = 5  # holding a real individual World Cup record (career/tournament/match)
# Global try/point leaderboards are almost entirely backs (wings, centres,
# fly-halves, fullbacks) by the nature of the sport — a flat bonus here
# would systematically inflate backs' achievement scores relative to
# forwards, who have no equivalent leaderboard for their own contributions.
# Kept deliberately small and tiered by rank (not by raw tries/points, which
# would also reward whichever era simply played a higher-scoring style) so
# it's a modest differentiator, not a dominant one.
TRY_POINTS_LEADER_TIERS = [(10, 6), (30, 3), (60, 1.5)]  # (top N, points)
# Regional/annual titles (Rugby Europe Championship, Pacific Nations Cup,
# Africa Cup, South American Championship, Six Nations, Rugby Championship/
# Tri Nations) are real, but we only have RWC squad lists, not separate
# rosters for these competitions — attribution is by nation + a player's
# RWC-active years overlapping the title period, which is a real but
# approximate signal (unlike every other source here, which matches an
# exact roster).
#
# Tuned across three rounds of empirical checking (compare average rating
# per nation before/after any change here):
#   1. Adding Six Nations/Rugby Championship uncapped, at the same weight as
#      every other regional comp, moved New Zealand's average player rating
#      +1.94 (one player +10) while EVERY Tier 2/3 nation dropped -0.4 to
#      -0.8 just from the relative percentile squeeze (ranking is zero-sum
#      within the achievement tier) — capped at 2 eras, later 1, to bound a
#      single dynasty career.
#   2. Capping (and even halving the shared weight) still left Georgia and
#      Uruguay's whole-roster AVERAGE above several Tier 1 nations (France,
#      Ireland, Scotland, Wales, Argentina) — not from stacking, but because
#      Rugby Europe/South American Championship have been so uncontested for
#      so long that the title credits nearly the ENTIRE roster (87% of
#      Georgia's 116 players carry it, vs 33% of Scotland's 193). This
#      predates today's Six Nations addition — it was already true at the
#      original weight, just not visible until the full nation-by-nation
#      average was checked.
#   3. The actual fix wasn't capping harder, it was recognizing DYNASTY_
#      TITLE_POINTS (Six Nations, Rugby Championship/Tri Nations) and
#      LEGACY_TITLE_POINTS (Rugby Europe, Pacific, Africa, South American
#      comps) aren't the same signal and never were — winning Six Nations
#      means beating England/France/Ireland at their best; winning Rugby
#      Europe usually means beating Romania/Spain/Portugal. Treating them
#      identically is why France (81% regional-title coverage, similar to
#      Georgia's 87%, from genuinely sustained Five/Six Nations excellence)
#      was landing BELOW Georgia despite being a far more accomplished
#      rugby nation by every other measure. Weighting dynasty titles higher
#      than legacy ones fixes the ordering without re-inflating New
#      Zealand-style dynasty stacking (still capped, see *_TITLE_CAP below)
#      or fully erasing Namibia/Fiji/Samoa's real, still-credited signal.
DYNASTY_TITLE_POINTS = 3    # Six Nations, Rugby Championship/Tri Nations
DYNASTY_TITLE_CAP = 2
LEGACY_TITLE_POINTS = 1     # Rugby Europe, Pacific, Africa, South American comps
LEGACY_TITLE_CAP = 1
WORLD_CUP_APPEARANCE_POINTS = 3
CAPS_POINTS = 0.3
# Longevity IS capped, unlike achievements — pure durability (caps, squad
# longevity) with zero individual recognition was reaching the high-80s,
# on par with genuinely decorated players. A 100+ cap career with no
# trophy-case credit is real and should clearly separate from a one-cap
# squad filler, which the cap still allows — it just can't also compete
# with an actual World Cup win or Player of the Year award for the very
# top of the scale, which is what achievements are supposed to gate.
LONGEVITY_CAP = 18

# Stage 2 percentile -> normal-curve mapping
RATING_MEAN = 73
RATING_STD = 7
RATING_FLOOR = 50
RATING_CEIL = 98

# Settled rugby history — which nation won each tournament. Used to derive
# "World Cup winner" for EVERY player in that squad, not just whoever
# happened to get individually flagged during manual research.
RWC_WINNERS = {
    1987: "New Zealand", 1991: "Australia", 1995: "South Africa",
    1999: "Australia", 2003: "England", 2007: "South Africa",
    2011: "New Zealand", 2015: "New Zealand", 2019: "South Africa",
    2023: "South Africa",
}

# Every nation's real, non-winning World Cup knockout result, every
# tournament they didn't win outright (win-years are excluded here — already
# fully credited via RWC_WINNERS/RWC_WINNER_POINTS above, uncapped). Sourced
# from Wikipedia's year-by-year RWC knockout-stage results. "Samoa" (not
# "Western Samoa") for 1991/1995 to match this dataset's nation naming —
# norm_nation/the squad data already normalize the old name away. Ireland's
# 1999 exit was a QF PLAY-OFF loss to Argentina (24-28) — they never reached
# the actual last-8 that year, so it's correctly absent here, not a missed
# entry. South Africa has zero "Final" entries — 4 finals reached, 4 won.
RWC_KNOCKOUT_RUNS = {
    (1991, "New Zealand"): "SF",   # 3rd place
    (1995, "New Zealand"): "Final",
    (1999, "New Zealand"): "SF",   # 4th place
    (2003, "New Zealand"): "QF",
    (2007, "New Zealand"): "QF",
    (2019, "New Zealand"): "SF",   # 3rd place
    (2023, "New Zealand"): "Final",

    (1999, "South Africa"): "SF",  # 3rd place
    (2003, "South Africa"): "QF",
    (2011, "South Africa"): "QF",
    (2015, "South Africa"): "SF",  # 3rd place

    (1987, "England"): "QF",
    (1991, "England"): "Final",
    (1995, "England"): "SF",       # 4th place
    (1999, "England"): "QF",
    (2007, "England"): "Final",
    (2011, "England"): "QF",
    (2019, "England"): "Final",
    (2023, "England"): "SF",       # 3rd place

    (1987, "Australia"): "SF",     # 4th place
    (1995, "Australia"): "QF",
    (2003, "Australia"): "Final",
    (2007, "Australia"): "QF",
    (2011, "Australia"): "SF",     # 3rd place
    (2015, "Australia"): "Final",
    (2019, "Australia"): "QF",

    (1987, "France"): "Final",
    (1991, "France"): "QF",
    (1995, "France"): "SF",        # 3rd place
    (1999, "France"): "Final",
    (2003, "France"): "SF",        # 4th place
    (2007, "France"): "SF",        # 4th place
    (2011, "France"): "Final",
    (2015, "France"): "QF",
    (2019, "France"): "QF",
    (2023, "France"): "QF",

    (1987, "Wales"): "SF",         # 3rd place
    (1999, "Wales"): "QF",
    (2003, "Wales"): "QF",
    (2011, "Wales"): "SF",         # 4th place
    (2015, "Wales"): "QF",
    (2019, "Wales"): "SF",         # 4th place
    (2023, "Wales"): "QF",

    (1987, "Ireland"): "QF",
    (1991, "Ireland"): "QF",
    (1995, "Ireland"): "QF",
    (2003, "Ireland"): "QF",
    (2011, "Ireland"): "QF",
    (2015, "Ireland"): "QF",
    (2019, "Ireland"): "QF",
    (2023, "Ireland"): "QF",

    (1987, "Scotland"): "QF",
    (1991, "Scotland"): "SF",      # 4th place
    (1995, "Scotland"): "QF",
    (1999, "Scotland"): "QF",
    (2003, "Scotland"): "QF",
    (2007, "Scotland"): "QF",
    (2015, "Scotland"): "QF",

    (1987, "Fiji"): "QF",
    (2007, "Fiji"): "QF",
    (2023, "Fiji"): "QF",
    (1991, "Canada"): "QF",
    (1991, "Samoa"): "QF",
    (1995, "Samoa"): "QF",
    (1999, "Argentina"): "QF",
    (2007, "Argentina"): "SF",     # 3rd place
    (2011, "Argentina"): "QF",
    (2015, "Argentina"): "SF",     # 4th place
    (2023, "Argentina"): "SF",     # 3rd place
    (2019, "Japan"): "QF",
}

# Complete winners + nominees, 2001-2025, transcribed from Wikipedia's
# "World Rugby Men's 15s Player of the Year" table. 2020 has no entry at
# all — no award was given that year (COVID-disrupted season), not a gap.
POTY_TABLE = {
    2001: {"winner": ("Keith Wood", "Ireland"), "nominees": [
        ("George Gregan", "Australia"), ("George Smith", "Australia"),
        ("Jonny Wilkinson", "England"), ("Brian O'Driscoll", "Ireland")]},
    2002: {"winner": ("Fabien Galthié", "France"), "nominees": [
        ("Jason Robinson", "England"), ("Brian O'Driscoll", "Ireland"),
        ("Richie McCaw", "New Zealand"), ("Joe van Niekerk", "South Africa")]},
    2003: {"winner": ("Jonny Wilkinson", "England"), "nominees": [
        ("Phil Waugh", "Australia"), ("Steve Thompson", "England"),
        ("Imanol Harinordoquy", "France"), ("Richie McCaw", "New Zealand")]},
    2004: {"winner": ("Schalk Burger", "South Africa"), "nominees": [
        ("Matt Giteau", "Australia"), ("Serge Betsen", "France"),
        ("Gordon D'Arcy", "Ireland"), ("Marius Joubert", "South Africa")]},
    2005: {"winner": ("Dan Carter", "New Zealand"), "nominees": [
        ("Richie McCaw", "New Zealand"), ("Tana Umaga", "New Zealand"),
        ("Bryan Habana", "South Africa"), ("Victor Matfield", "South Africa")]},
    2006: {"winner": ("Richie McCaw", "New Zealand"), "nominees": [
        ("Chris Latham", "Australia"), ("Paul O'Connell", "Ireland"),
        ("Dan Carter", "New Zealand"), ("Fourie du Preez", "South Africa")]},
    2007: {"winner": ("Bryan Habana", "South Africa"), "nominees": [
        ("Felipe Contepomi", "Argentina"), ("Juan Martín Hernández", "Argentina"),
        ("Yannick Jauzion", "France"), ("Richie McCaw", "New Zealand")]},
    2008: {"winner": ("Shane Williams", "Wales"), "nominees": [
        ("Sergio Parisse", "Italy"), ("Dan Carter", "New Zealand"),
        ("Mike Blair", "Scotland"), ("Ryan Jones", "Wales")]},
    2009: {"winner": ("Richie McCaw", "New Zealand"), "nominees": [
        ("Matt Giteau", "Australia"), ("Tom Croft", "England"),
        ("Jamie Heaslip", "Ireland"), ("Brian O'Driscoll", "Ireland"),
        ("Fourie du Preez", "South Africa"), ("François Steyn", "South Africa")]},
    2010: {"winner": ("Richie McCaw", "New Zealand"), "nominees": [
        ("Kurtley Beale", "Australia"), ("David Pocock", "Australia"),
        ("Imanol Harinordoquy", "France"), ("Mils Muliaina", "New Zealand"),
        ("Victor Matfield", "South Africa")]},
    2011: {"winner": ("Thierry Dusautoir", "France"), "nominees": [
        ("Will Genia", "Australia"), ("David Pocock", "Australia"),
        ("Jerome Kaino", "New Zealand"), ("Ma'a Nonu", "New Zealand"),
        ("Piri Weepu", "New Zealand")]},
    2012: {"winner": ("Dan Carter", "New Zealand"), "nominees": [
        ("Owen Farrell", "England"), ("Frédéric Michalak", "France"),
        ("Richie McCaw", "New Zealand")]},
    2013: {"winner": ("Kieran Read", "New Zealand"), "nominees": [
        ("Sergio Parisse", "Italy"), ("Ben Smith", "New Zealand"),
        ("Eben Etzebeth", "South Africa"), ("Leigh Halfpenny", "Wales")]},
    2014: {"winner": ("Brodie Retallick", "New Zealand"), "nominees": [
        ("Johnny Sexton", "Ireland"), ("Julian Savea", "New Zealand"),
        ("Willie le Roux", "South Africa"), ("Duane Vermeulen", "South Africa")]},
    2015: {"winner": ("Dan Carter", "New Zealand"), "nominees": [
        ("Michael Hooper", "Australia"), ("David Pocock", "Australia"),
        ("Julian Savea", "New Zealand"), ("Greig Laidlaw", "Scotland"),
        ("Alun Wyn Jones", "Wales")]},
    2016: {"winner": ("Beauden Barrett", "New Zealand"), "nominees": [
        ("Owen Farrell", "England"), ("Maro Itoje", "England"),
        ("Billy Vunipola", "England"), ("Jamie Heaslip", "Ireland"),
        ("Dane Coles", "New Zealand")]},
    2017: {"winner": ("Beauden Barrett", "New Zealand"), "nominees": [
        ("Israel Folau", "Australia"), ("Owen Farrell", "England"),
        ("Maro Itoje", "England"), ("Rieko Ioane", "New Zealand")]},
    2018: {"winner": ("Johnny Sexton", "Ireland"), "nominees": [
        ("Beauden Barrett", "New Zealand"), ("Rieko Ioane", "New Zealand"),
        ("Faf de Klerk", "South Africa"), ("Malcolm Marx", "South Africa")]},
    2019: {"winner": ("Pieter-Steph du Toit", "South Africa"), "nominees": [
        ("Tom Curry", "England"), ("Ardie Savea", "New Zealand"),
        ("Cheslin Kolbe", "South Africa"), ("Joe Taufete'e", "USA"),
        ("Alun Wyn Jones", "Wales")]},
    # 2020: not awarded.
    2021: {"winner": ("Antoine Dupont", "France"), "nominees": [
        ("Michael Hooper", "Australia"), ("Samu Kerevi", "Australia"),
        ("Maro Itoje", "England")]},
    2022: {"winner": ("Josh van der Flier", "Ireland"), "nominees": [
        ("Lukhanyo Am", "South Africa"), ("Antoine Dupont", "France"),
        ("Johnny Sexton", "Ireland")]},
    2023: {"winner": ("Ardie Savea", "New Zealand"), "nominees": [
        ("Eben Etzebeth", "South Africa"), ("Antoine Dupont", "France"),
        ("Bundee Aki", "Ireland")]},
    2024: {"winner": ("Pieter-Steph du Toit", "South Africa"), "nominees": [
        ("Caelan Doris", "Ireland"), ("Eben Etzebeth", "South Africa"),
        ("Cheslin Kolbe", "South Africa")]},
    2025: {"winner": ("Malcolm Marx", "South Africa"), "nominees": [
        ("Louis Bielle-Biarrey", "France"), ("Pieter-Steph du Toit", "South Africa"),
        ("Ox Nche", "South Africa")]},
}

# ---------- position normalization ----------
# Checked in order; first match wins. Raw strings are lower-cased first.
# NB "first five-eighth" (NZ) must be checked before the generic five-eighth
# rule, and "half-back" (NZ term for scrum-half) before Fullback's "back".
POSITION_RULES = [
    # Full-tournament squad lists (unlike a single matchday XV) essentially
    # never distinguish loosehead from tighthead prop, so both fold into
    # one "Prop" slot rather than leaving a Tighthead slot that's always empty.
    (r"tight-?\s?head|loose-?\s?head|\bprop\b", "Prop"),
    (r"hooker", "Hooker"),
    (r"lock|second[\s-]?row", "Lock"),
    (r"flanker|breakaway|blindside|openside|wing[\s-]?forward", "Flanker"),
    (r"number\s?8|no\.?\s?8|eighth[\s-]?man|^n8$|^no8$", "Number 8"),
    (r"scrum|half-?back", "Scrum-half"),
    (r"fly[\s-]?half|outside[\s-]?half|out[\s-]?half|stand[\s-]?off|first\s?five", "Fly-half"),
    (r"centre|center|five[\s-]?eighth|midfield", "Centre"),
    (r"wing", "Wing"),
    (r"full[\s-]?back", "Fullback"),
    # Some tournaments' tables (notably 2023) don't split flanker/No.8 at
    # all and just say "Back row" / "Loose forward" — can't be resolved to
    # one slot from this source, so it's expanded into BOTH downstream.
    (r"back[\s-]?row|loose[\s-]?forward|flank[\s-]?forward", "BackRowGeneric"),
]

# Exact abbreviation codes some Wikipedia tables use instead of words.
POSITION_ABBREVIATIONS = {
    "pr": "Prop", "lh": "Prop", "th": "Prop",
    "hk": "Hooker",
    "lk": "Lock", "lo": "Lock", "l2": "Lock",
    "fl": "Flanker", "fr": "Flanker", "lf": "BackRowGeneric",
    "n8": "Number 8", "no8": "Number 8",
    "sh": "Scrum-half",
    "fh": "Fly-half", "fy": "Fly-half",
    "ce": "Centre", "ct": "Centre", "cn": "Centre",
    "wg": "Wing", "wi": "Wing", "w": "Wing",
    "fb": "Fullback",
}


def normalize_position(raw):
    if not raw:
        return None
    s = raw.strip().lower()
    if s in POSITION_ABBREVIATIONS:
        return POSITION_ABBREVIATIONS[s]
    for pattern, slot in POSITION_RULES:
        if re.search(pattern, s):
            return slot
    return None


def norm_name(name):
    return re.sub(r"[^a-z]", "", name.lower())


# Same rugby nation, different name at different points in RWC history —
# normalized so chemistry/dedup treats them as one nation.
NATION_ALIASES = {
    "Western Samoa": "Samoa",
    "United States": "USA",
    "United States of America": "USA",
}


def norm_nation(nation):
    return NATION_ALIASES.get(nation, nation)


# Dedup is by (name, nation) — with no unique player IDs from Wikipedia's
# squad tables, two different real people sharing a name and nation
# otherwise get silently merged into one. Found by looking for career caps
# that DECREASE between tournaments (impossible for one continuous career)
# or position jumps no real player makes (scrum-half <-> lock). Confirmed
# manually against real career history, not guessed. This list is a floor,
# not a ceiling — it covers what two targeted heuristics surfaced, not an
# exhaustive audit of all 3,900+ players.
IDENTITY_SPLITS = {
    ("Richard Hill", "England"): {
        1987: "Richard Hill (scrum-half)", 1991: "Richard Hill (scrum-half)",
    },  # 1999/2003 flanker (2003 RWC winner, HOF 2025) keeps the plain name
    ("Jonathan Davies", "Wales"): {
        1987: "Jonathan Davies (1980s fly-half)",
    },  # 2011/2019 modern centre keeps the plain name
    ("Matt Burke", "Australia"): {
        1987: "Matt Burke (1987 wing)",
    },  # 1995/1999/2003 fullback (6->38->72 caps) keeps the plain name
    ("Gareth Thomas", "Wales"): {
        2023: "Gareth Thomas (2023 prop)",
    },  # 1995-2007 back (0->36->68->95 caps, one real career) keeps the plain name
    ("Andy Moore", "Wales"): {
        1995: "Andy Moore (scrum-half)", 1999: "Andy Moore (lock)",
    },
    ("Andy Ferreira", "Zimbabwe"): {
        1987: "Andy Ferreira (1987 fullback)", 1991: "Andy Ferreira (1991 scrum-half)",
    },  # caps 16->6 and fullback->scrum-half, same impossible pattern as the above
}


def apply_identity_split(name, nation, year):
    override = IDENTITY_SPLITS.get((name, nation))
    if override and year in override:
        return override[year]
    return name


def load_squads():
    appearances = []
    unmapped = defaultdict(int)
    for year in YEARS:
        path = SQUADS_DIR / f"{year}.json"
        if not path.exists():
            print(f"WARNING: missing {path}")
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))
        seen = set()
        for r in rows:
            # Some tournaments' source tables (2023) bake a " (c)" captain
            # marker into the name itself. Left in, it would silently
            # fragment a captain's career into two "different" players —
            # their captaincy year(s) grouped separately from every other
            # year, losing whatever achievements/longevity landed on the
            # other half (e.g. Siya Kolisi's 2023 World Cup win used to
            # detach from his 2015/2019 appearances this way).
            clean_name = re.sub(r"\s*\(c\)\s*$", "", r["name"])
            key = (clean_name, r["nation"], r["year"])
            if key in seen:
                continue
            seen.add(key)
            pos = normalize_position(r.get("position_raw", ""))
            if pos is None:
                unmapped[r.get("position_raw", "<empty>")] += 1
                continue
            nation = norm_nation(r["nation"])
            name = apply_identity_split(clean_name, nation, r["year"])
            # Undifferentiated "Back row" can't be resolved to Flanker vs
            # Number 8 from this source, so make the player pickable under
            # both rather than dropping them or guessing.
            slot_positions = ["Flanker", "Number 8"] if pos == "BackRowGeneric" else [pos]
            for slot_pos in slot_positions:
                appearances.append({
                    "name": name,
                    "nation": nation,
                    "year": r["year"],
                    "position": slot_pos,
                    "caps": r.get("caps"),
                    "source_notes": r.get("source_notes", ""),
                })
    if unmapped:
        print("Unmapped position strings (skipped):")
        for k, v in sorted(unmapped.items(), key=lambda x: -x[1]):
            print(f"  {v:4d}  {k!r}")
    return appearances


def load_modern_ratings():
    modern = json.loads((BASE / "modern_players.json").read_text(encoding="utf-8"))
    return {norm_name(p["name"]): p for p in modern}


def load_captains():
    """captain -> {(norm_name, nation): count of World Cups captained}."""
    counts = defaultdict(int)
    for fname in ["captains_raw_1987_1995.json", "captains_raw_1999_2007.json", "captains_raw_2011_2019.json"]:
        data = json.loads((BASE / fname).read_text(encoding="utf-8"))
        for year, by_nation in data["captains"].items():
            for nation, name in by_nation.items():
                counts[(norm_name(name), norm_nation(nation))] += 1
    # 2023 captains are already marked "(c)" in rwc_squads/2023.json itself
    # (handled directly in load_squads via IDENTITY_SPLITS-style stripping),
    # so pull them the same way here for the honors count.
    rows = json.loads((SQUADS_DIR / "2023.json").read_text(encoding="utf-8"))
    for r in rows:
        if r["name"].endswith("(c)"):
            clean = re.sub(r"\s*\(c\)\s*$", "", r["name"])
            counts[(norm_name(clean), norm_nation(r["nation"]))] += 1
    return counts


def load_lions():
    """player -> number of Lions tours selected for (1977-2021)."""
    counts = defaultdict(int)
    data = json.loads((BASE / "lions_squads_raw.json").read_text(encoding="utf-8"))
    for year, entries in data["tours"].items():
        for entry in entries:
            name, nation = entry.split("|")
            counts[(norm_name(name), norm_nation(nation))] += 1
    return counts


def load_nation_records():
    """(norm_name, nation) -> count of nation-record categories held (most
    capped / top tries / top points, each independently)."""
    counts = defaultdict(int)
    for fname in ["nation_records_pacific_asia.json", "nation_records_europe_americas.json", "nation_records_tier1.json"]:
        data = json.loads((BASE / fname).read_text(encoding="utf-8"))
        for nation, cats in data["records"].items():
            for cat in ("most_capped", "top_tries", "top_points"):
                for name, value in cats.get(cat, []):
                    counts[(norm_name(name), norm_nation(nation))] += 1
    return counts


def load_rwc_records():
    """(norm_name, nation) -> count of individual RWC records held."""
    counts = defaultdict(int)
    data = json.loads((BASE / "rwc_records_raw.json").read_text(encoding="utf-8"))
    for section in ("career_records", "single_tournament_records", "single_match_records"):
        for r in data.get(section, []):
            counts[(norm_name(r["name"]), norm_nation(r["nation"]))] += 1
    return counts


def load_try_point_leaders():
    """(norm_name, nation) -> bonus points from tiered try/point-leader rank.
    Deliberately small and rank-tiered, not proportional to raw tries/points
    — see TRY_POINTS_LEADER_TIERS comment."""

    def tier_points(rank):
        for top_n, pts in TRY_POINTS_LEADER_TIERS:
            if rank <= top_n:
                return pts
        return 0

    bonus = defaultdict(float)
    data = json.loads((BASE / "try_point_leaders_raw.json").read_text(encoding="utf-8"))
    for section in ("tries", "points"):
        for entry in data.get(section, []):
            pts = tier_points(entry["rank"])
            if pts:
                bonus[(norm_name(entry["name"]), norm_nation(entry["nation"]))] += pts
    return bonus


def load_dream_team():
    """(norm_name, nation) -> 1 if named to the 2003 official 'team of the
    Tournament' (the only year with a genuine officially-published one —
    see dream_team_raw.json for the correction history on this)."""
    members = set()
    data = json.loads((BASE / "dream_team_raw.json").read_text(encoding="utf-8"))
    for entry in data.get("2003", []):
        members.add((norm_name(entry["name"]), norm_nation(entry["nation"])))
    return members


def load_annual_dream_team():
    """(norm_name, nation) -> count of years named to World Rugby's real
    annual Men's 15s Dream Team of the Year (2021-2025 — the only years it
    has existed)."""
    counts = defaultdict(int)
    data = json.loads((BASE / "annual_dream_team_raw.json").read_text(encoding="utf-8"))
    for year, entries in data.items():
        if not year.isdigit():
            continue  # skip "source"/"note" metadata keys
        for entry in entries:
            counts[(norm_name(entry["name"]), norm_nation(entry["nation"]))] += 1
    return counts


def _merge_spans(raw_spans):
    """{nation: [(start, end), ...]} -> same, with adjacent/overlapping
    spans (gap of 1 year or less) merged — "won 6 years running" is one
    sustained era of excellence, not 6 independent achievements."""
    merged = {}
    for nation, spans in raw_spans.items():
        spans = sorted(spans)
        out = []
        for start, end in spans:
            if out and start <= out[-1][1] + 1:
                out[-1] = (out[-1][0], max(out[-1][1], end))
            else:
                out.append((start, end))
        merged[nation] = out
    return merged


# Six Nations/Rugby Championship are kept in a separate span group from the
# other regional comps (Rugby Europe, Pacific, Africa, South America) so
# they can be weighted and capped independently — see DYNASTY_TITLE_POINTS/
# LEGACY_TITLE_POINTS. These are genuinely different signals: Six Nations/
# Rugby Championship are contested by the sport's best teams every year,
# while the legacy comps are frequently near-uncontested by comparison
# (Georgia's Rugby Europe, Uruguay's more recent South American
# Championship) — pooling them into one shared weight/cap either overrates
# the legacy comps relative to how competitive they really are, or
# underrates the dynasty comps relative to how hard they are to win.
LEGACY_REGIONAL_COMPS = (
    "rugby_europe_championship", "pacific_rim_championship", "pacific_tri_nations",
    "pacific_nations_cup", "africa_cup", "south_american_championship",
)
DYNASTY_REGIONAL_COMPS = ("six_nations_championship", "tri_nations_rugby_championship")


def load_regional_titles():
    """-> (legacy_spans, dynasty_spans), each {nation: [(start, end), ...]},
    for the overlap-with-RWC-years attribution."""

    def parse_period(period):
        # "2004-06" -> (2004, 2006); "2000" -> (2000, 2000); "2016-17" -> (2016, 2017)
        if "-" in period:
            start_s, end_s = period.split("-")
            start = int(start_s)
            end_s = end_s.strip()
            end = int(start_s[:4 - len(end_s)] + end_s) if len(end_s) < 4 else int(end_s)
            return (start, end)
        y = int(period)
        return (y, y)

    data = json.loads((BASE / "regional_titles_raw.json").read_text(encoding="utf-8"))

    def spans_for(comps):
        raw_spans = defaultdict(list)
        for comp in comps:
            for entry in data.get(comp, []):
                nations = entry["nation"] if isinstance(entry["nation"], list) else [entry["nation"]]
                start, end = parse_period(entry["period"])
                for nation in nations:
                    raw_spans[norm_nation(nation)].append((start, end))
        return _merge_spans(raw_spans)

    return spans_for(LEGACY_REGIONAL_COMPS), spans_for(DYNASTY_REGIONAL_COMPS)


def _era_overlap_count(nation, years, title_spans):
    spans = title_spans.get(nation, [])
    count = 0
    for start, end in spans:
        if any(start - 1 <= y <= end + 1 for y in years):
            count += 1
    return count


def regional_titles_for(nation, years, legacy_spans, dynasty_spans):
    """Real but approximate: we only have RWC squad lists, not separate
    regional-competition rosters, so a title counts for a player if their
    known RWC-active years overlap the title period (+/- 1 year, since a
    squad's core is usually stable across adjacent seasons).

    Returns (legacy_eras, dynasty_eras), each capped independently (see
    LEGACY_TITLE_CAP / DYNASTY_TITLE_CAP) — some legacy comps have
    essentially uncontested repeat winners too (Georgia has won Rugby Europe
    in all but a handful of years since 2000), so a single shared cap treats
    "won a weak regional comp almost by default" the same as "won a genuine
    dynasty in a comp the whole Tier 1 world contests" — exactly backwards.
    Kept as two separate counts (not pre-multiplied by points) since legacy
    and dynasty titles are weighted differently — see DYNASTY_TITLE_POINTS/
    LEGACY_TITLE_POINTS."""
    legacy = min(_era_overlap_count(nation, years, legacy_spans), LEGACY_TITLE_CAP)
    dynasty = min(_era_overlap_count(nation, years, dynasty_spans), DYNASTY_TITLE_CAP)
    return legacy, dynasty


def load_honors():
    """POTY (winner + nominee) from POTY_TABLE, HOF from legends_raw.json,
    plus captaincy/Lions/nation-records/RWC-records/try-point-leader
    rank/Dream Team from their own loaders. Keyed by (norm_name, nation) —
    name alone risks crediting the wrong person when two different players
    in different countries share a name."""
    by_key = defaultdict(lambda: {
        "poty": 0, "poty_nominee": 0, "hof": 0, "dream_team": 0, "annual_dream_team": 0,
        "captain": 0, "lions": 0, "nation_record": 0, "rwc_record": 0, "try_point_bonus": 0.0,
    })

    for year, entry in POTY_TABLE.items():
        wname, wnation = entry["winner"]
        by_key[(norm_name(wname), norm_nation(wnation))]["poty"] += 1
        for nname, nnation in entry["nominees"]:
            by_key[(norm_name(nname), norm_nation(nnation))]["poty_nominee"] += 1

    raw = json.loads((BASE / "legends_raw.json").read_text(encoding="utf-8"))
    for p in raw:
        for a in p.get("achievements", []):
            if a["award"] == "World Rugby Hall of Fame inductee":
                by_key[(norm_name(p["name"]), norm_nation(p["nation"]))]["hof"] += 1

    for key, count in load_captains().items():
        by_key[key]["captain"] = count
    for key, count in load_lions().items():
        by_key[key]["lions"] = count
    for key, count in load_nation_records().items():
        by_key[key]["nation_record"] = count
    for key, count in load_rwc_records().items():
        by_key[key]["rwc_record"] = count
    for key, bonus in load_try_point_leaders().items():
        by_key[key]["try_point_bonus"] = bonus
    for key in load_dream_team():
        by_key[key]["dream_team"] = 1
    for key, count in load_annual_dream_team().items():
        by_key[key]["annual_dream_team"] = count

    return by_key


def raw_score(modern, years, nation, max_caps, honors, title_spans):
    """Stage 1: composite used only to RANK players — see docstring.
    Achievements and production are uncapped (multi-time winners keep
    separating at the top); longevity is capped (see LONGEVITY_CAP)."""
    production = modern["rating"] if modern else 0

    rwc_wins = sum(1 for y in years if RWC_WINNERS.get(y) == nation)
    legacy_titles, dynasty_titles = regional_titles_for(nation, years, *title_spans)
    regional_titles = legacy_titles + dynasty_titles
    knockout_values = [KNOCKOUT_STAGE_POINTS[stage] for y in years
                       if (stage := RWC_KNOCKOUT_RUNS.get((y, nation))) is not None]
    # Capped at the best RWC_KNOCKOUT_CAP results, not every one — a long
    # career can otherwise stack this across most of a nation's own World
    # Cups (see RWC_KNOCKOUT_CAP comment above), dominant nations included.
    rwc_knockouts = sum(sorted(knockout_values, reverse=True)[:RWC_KNOCKOUT_CAP])
    achievements = (
        rwc_wins * RWC_WINNER_POINTS
        + honors["poty"] * POTY_POINTS
        + honors["poty_nominee"] * POTY_NOMINEE_POINTS
        + honors["hof"] * HOF_POINTS
        + honors["dream_team"] * DREAM_TEAM_POINTS
        + honors["annual_dream_team"] * ANNUAL_DREAM_TEAM_POINTS
        + honors["captain"] * CAPTAIN_POINTS
        + honors["lions"] * LIONS_POINTS
        + honors["nation_record"] * NATION_RECORD_POINTS
        + honors["rwc_record"] * RWC_RECORD_POINTS
        + honors["try_point_bonus"]
        + legacy_titles * LEGACY_TITLE_POINTS
        + dynasty_titles * DYNASTY_TITLE_POINTS
        + rwc_knockouts
    )

    longevity = len(years) * WORLD_CUP_APPEARANCE_POINTS
    if max_caps:
        longevity += max_caps * CAPS_POINTS
    longevity = min(longevity, LONGEVITY_CAP)

    breakdown = {
        "production": round(production, 1),
        "achievements": round(achievements, 1),
        "longevity": round(longevity, 1),
        "rwc_wins": rwc_wins,
        "poty": honors["poty"],
        "poty_nominee": honors["poty_nominee"],
        "hof": honors["hof"],
        "dream_team": honors["dream_team"],
        "annual_dream_team": honors["annual_dream_team"],
        "captain": honors["captain"],
        "lions": honors["lions"],
        "nation_record": honors["nation_record"],
        "rwc_record": honors["rwc_record"],
        "try_point_bonus": round(honors["try_point_bonus"], 1),
        "regional_titles": regional_titles,
        "rwc_knockouts": round(rwc_knockouts, 1),
    }
    return production + achievements + longevity, breakdown


def scores_to_ratings(master, scores):
    """Stage 2: percentile rank -> inverse normal CDF -> bell-curve rating.

    Ranked SEPARATELY within each rating_source tier (production vs
    achievement-only), each mapped through the identical target curve,
    rather than one global ranking. A global ranking would let "having any
    real production data at all" dominate "how good the achievement
    record is" — almost every production-tier player carries a
    substantial nonzero score while ~90% of the achievement tier carries
    none, so pooled together the small production tier occupies nearly
    the entire top of the population regardless of how ordinary any
    individual production player's real stats actually were. Since
    production only exists for 2018-2025, that tier gap IS the era gap:
    a team drafted entirely from 1987 must be able to compete with one
    drafted entirely from 2019, on average, and ranking within tier is
    what actually delivers that instead of just moving the gap around.
    A within-tier World Cup year de-trend (subtracting each year-cohort's
    own mean before ranking) was tried and reverted: with longevity now
    capped (see LONGEVITY_CAP), most achievement-only players with no
    honors already land on the exact same raw score regardless of era, so
    de-trending's per-player adjustment — which depends on exactly which
    years a player appeared in — was pulling tied players apart based on
    noise in their specific year-cohort's composition, not on anything
    real. The residual year-to-year spread without it is small (~5 points
    across all 10 tournaments, down from ~14 before tier separation) and
    doesn't produce that kind of within-squad rank inversion.

    KNOWN LIMITATION, investigated and left as-is: because percentile-of-n
    is used, the smaller production tier (362 players) can't mathematically
    reach as extreme a top percentile as the larger achievement tier (3,535
    players) — the single best of 362 tops out around percentile 99.86%
    (rating ~94), vs ~99.99% (rating ~98) for the single best of 3,535,
    regardless of how dominant either actually is. A standardize-then-rank-
    together fix was tried (z-score each tier against its own mean/std,
    then rank everyone in one combined pool) and reverted: it didn't
    actually raise the production tier's ceiling (Antoine Dupont, genuinely
    elite by real match data, still capped at 88) because the two tiers'
    raw-score SHAPES differ enormously, not just their scale — the
    achievement tier is heavily right-skewed (most players cluster near the
    LONGEVITY_CAP floor, with rare legends like Richie McCaw sitting 11+
    standard deviations out in a long tail), while the production tier is
    comparatively evenly spread (its best player sits under 4 standard
    deviations out). Standardizing to the same mean/std doesn't equalize a
    shape difference that large, and it also pulled the two tiers' MEANS
    apart (72.2 vs 73.1) instead of leaving them equal — a straight
    regression on the property this whole tier-separation exists to
    protect. Reverted rather than ship a change that regresses a verified
    invariant without delivering the fix it was meant to make.
    """
    tiers = defaultdict(list)  # rating_source -> [index, ...]
    for i, p in enumerate(master):
        tiers[p["rating_source"]].append(i)

    ratings = [0] * len(scores)
    for tier_name, indices in tiers.items():
        tier_scores = [scores[i] for i in indices]
        n = len(tier_scores)
        order = sorted(range(n), key=lambda k: tier_scores[k])
        j = 0
        while j < n:
            k = j
            while k + 1 < n and tier_scores[order[k + 1]] == tier_scores[order[j]]:
                k += 1
            # Tied raw scores share the average percentile of their tied
            # block (standard rank-tie handling) so identical inputs get
            # identical output ratings rather than an arbitrary tiebreak.
            avg_rank = (j + k) / 2
            percentile = (avg_rank + 0.5) / n
            z = norm.ppf(percentile)
            rating = round(RATING_MEAN + z * RATING_STD)
            rating = max(RATING_FLOOR, min(RATING_CEIL, rating))
            for t in range(j, k + 1):
                ratings[indices[order[t]]] = rating
            j = k + 1
    return ratings


def main():
    appearances = load_squads()
    print(f"\nLoaded {len(appearances)} squad appearances across {len(YEARS)} tournaments")

    modern_by_name = load_modern_ratings()
    honors_by_key = load_honors()
    title_spans = load_regional_titles()
    EMPTY_HONORS = {
        "poty": 0, "poty_nominee": 0, "hof": 0, "dream_team": 0, "annual_dream_team": 0,
        "captain": 0, "lions": 0, "nation_record": 0, "rwc_record": 0, "try_point_bonus": 0.0,
    }

    players = defaultdict(lambda: {"appearances": [], "positions": defaultdict(int)})
    for a in appearances:
        key = (a["name"], a["nation"])
        players[key]["appearances"].append(a)
        players[key]["positions"][a["position"]] += 1

    master = []
    scores = []
    for (name, nation), info in players.items():
        nkey = norm_name(name)
        primary_position = max(info["positions"].items(), key=lambda kv: kv[1])[0]
        all_positions = sorted(info["positions"].keys())
        years = sorted(set(a["year"] for a in info["appearances"]))
        max_caps = max((a["caps"] for a in info["appearances"] if a.get("caps")), default=None)

        modern = modern_by_name.get(nkey)
        honors = honors_by_key.get((nkey, nation), EMPTY_HONORS)
        score, breakdown = raw_score(modern, years, nation, max_caps, honors, title_spans)
        rating_source = "production" if modern else "achievements/longevity only"
        scores.append(score)

        # "name" is the internal dedup/grouping key — for IDENTITY_SPLITS
        # cases it carries a disambiguating suffix, e.g. "Andy Ferreira
        # (1987 fullback)". That suffix is what makes the two real Andy
        # Ferreiras separate players internally; it was never meant to be
        # shown to the user, so display_name strips it back to the real name.
        display_name = re.sub(r"\s*\([^)]*\)\s*$", "", name)
        master.append({
            "name": name,
            "display_name": display_name,
            "nation": nation,
            "position": primary_position,
            "positions": all_positions,
            "rating_breakdown": breakdown,
            "rating_source": rating_source,
            "world_cups": years,
            "max_caps": max_caps,
        })

    ratings = scores_to_ratings(master, scores)
    for p, rating in zip(master, ratings):
        p["rating"] = rating

    master.sort(key=lambda p: (p["position"], -p["rating"], p["name"]))
    (BASE / "players_master.json").write_text(json.dumps(master, indent=2), encoding="utf-8")

    # team_eras.json: (nation, year) -> roster
    eras = defaultdict(list)
    master_by_key = {(p["name"], p["nation"]): p for p in master}
    for a in appearances:
        p = master_by_key[(a["name"], a["nation"])]
        eras[(a["nation"], a["year"])].append({
            "name": p["name"],
            "display_name": p["display_name"],
            "position": a["position"],
            "rating": p["rating"],
        })
    team_eras = []
    for (nation, year), roster in sorted(eras.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        roster.sort(key=lambda p: -p["rating"])
        team_eras.append({"nation": nation, "year": year, "roster": roster})
    (BASE / "team_eras.json").write_text(json.dumps(team_eras, indent=2), encoding="utf-8")

    with open(BASE / "players_ratings.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "nation", "position", "all_positions", "rating", "production", "achievements",
                    "longevity", "rwc_wins", "rwc_knockouts", "poty", "poty_nominee", "hof", "dream_team",
                    "annual_dream_team", "captain", "lions", "nation_record", "rwc_record", "try_point_bonus",
                    "regional_titles", "world_cups", "max_caps"])
        for p in master:
            b = p["rating_breakdown"]
            w.writerow([p["name"], p["nation"], p["position"], "/".join(p["positions"]), p["rating"],
                        b["production"], b["achievements"], b["longevity"], b["rwc_wins"], b["rwc_knockouts"],
                        b["poty"], b["poty_nominee"], b["hof"], b["dream_team"], b["annual_dream_team"],
                        b["captain"], b["lions"], b["nation_record"], b["rwc_record"], b["try_point_bonus"],
                        b["regional_titles"], "/".join(str(y) for y in p["world_cups"]), p["max_caps"] or ""])

    print(f"\nWrote {len(master)} unique players to players_master.json")
    print(f"Wrote {len(team_eras)} team eras (nation x World Cup) to team_eras.json")
    counts = defaultdict(int)
    for p in master:
        counts[p["position"]] += 1
    for pos, n in sorted(counts.items()):
        print(f"  {pos}: {n}")
    modern_matched = sum(1 for p in master if p["rating_source"] == "production")
    print(f"Matched to real modern production data: {modern_matched} / {len(master)}")


if __name__ == "__main__":
    main()
