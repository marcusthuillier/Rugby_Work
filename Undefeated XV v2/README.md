# Undefeated XV v2

A rugby roster-building game built on real, sourced World Cup data. Draft a full
15-man matchday XV from real players — every World Cup squad, 1987-2023, plus
current (2018-2025) internationals — then pick literally any opponent, real
nation or real historical team, and see what your XV can do against them. Your
team keeps a persistent Elo rating that climbs or falls with every match you
play, so it's a genuine ladder, not a one-shot campaign.

This is a from-scratch redesign of the original [`Undefeated XV`](../Undefeated%20XV)
(still live on the website) — same real player/rating data underneath, completely
different game loop. Not deployed anywhere; developed here as its own thing.

## Play it

Static site, no build step. Needs a local server (not a `file://` double-click)
because it `fetch()`s JSON from `data/`:

```
cd "Undefeated XV v2"
python -m http.server 8000
# open http://localhost:8000
```

## How it works

1. **Build a 15-man XV** — a real matchday team sheet, shirt numbers 1-15:
   2 Props, Hooker, 2 Locks, 2 Flankers, Number 8, Scrum-half, Fly-half,
   2 Centres, 2 Wings, Fullback. Two ways to draft:
   - **Start the draft** — spin for a random real nation + World Cup squad,
     pick anyone from it who fills an open slot, repeat. *Change date*/
     *Change team* let you reroll just the year or just the nation once each
     per draft.
   - **Draft from the full list** — no spinning. Goes position-by-position in
     shirt-number order and lets you pick straight from every real player in
     the whole game eligible for that slot, searchable.

   Toggle "See the stats" off before starting either mode to draft blind — no
   ratings shown, players listed alphabetically instead of best-first.

2. **Chemistry** — same-nation picks link up; players who were literally on
   the same World Cup squad link up harder.

3. **Explore** — once your XV is full, pick *any* opponent: any of the 26
   real nations at their current Elo, or any real historical team from a
   specific World Cup (1999 New Zealand, 2023 Ireland, whoever actually
   existed, 1987-2023) — 270+ opponents total, searchable by nation or year.
   Simulating a match uses the same real-Elo-driven engine as the original
   game (win probability from the Elo gap, realistic rugby scorelines, no
   score that couldn't actually happen — see the original `Undefeated XV`
   README for the full simulation writeup, unchanged here).

4. **Climb the ladder** — your team starts at a fixed baseline Elo (1850,
   the same "average team" reference the rating-to-Elo conversion already
   uses) and moves after every match via the standard Elo formula
   (`K=32 · (actual − expected)`). The opponent's own Elo never moves — it's
   always a stable, real-world yardstick, not a two-way ladder. Your current
   Elo shows where you'd rank if slotted into the real current 26-nation
   table ("Ranked #9 of 27, between Argentina and Scotland").

5. **Save your team** — name it and it saves to your browser's `localStorage`
   (no login/accounts). Come back anytime from "Load a saved team" and keep
   playing matches with the same team, same Elo, same match history. A
   saved team auto-persists its Elo/history after every match it plays, no
   need to re-save each time.

## Where the ratings come from

Unchanged from the original game — same `players_master.json`/`team_eras.json`,
same two-stage percentile-rank rating system, same sourced achievement credit
(World Cup wins/knockout runs, POTY, HOF, Lions, nation records, regional
titles, try/point leaderboards, captaincy, Dream Teams). See
[`../Undefeated XV/README.md`](../Undefeated%20XV/README.md) for the full
methodology writeup and known limitations — this file only covers what's
different in v2 (the game loop), not the data underneath it.

## Rebuilding the data

v2 doesn't keep its own copy of the build pipeline (research-agent raw JSON,
`build_*.py` scripts) — that would just be a second, driftable copy of the
same thing. The 5 files in `data/` here are copied straight from
[`../Undefeated XV/data/`](../Undefeated%20XV/data) after a rebuild there. To
pick up a data change:

```
cd "../Undefeated XV/data"
python build_squads_final.py   # (plus whichever other build_*.py scripts changed)
cp players_master.json team_eras.json historical_elo.json rwc2027.json rwc_history.json "../../Undefeated XV v2/data/"
```

## Files

| File | Purpose |
|---|---|
| `index.html` / `style.css` / `main.js` | The game (draft, chemistry, match simulation, Explore/Elo ladder, save/load) |
| `data/players_master.json` | Final unique-player pool the game loads |
| `data/team_eras.json` | Browsable nation+year squads for the spin-draft mechanic |
| `data/rwc2027.json` | The real 2027 Rugby World Cup pool draw + current Elo — the "current nation" opponents |
| `data/historical_elo.json` | Each nation's real Elo right before each RWC, 1987-2023 — the historical opponents |
| `data/rwc_history.json` | Real pool compositions + knockout results, 1987-2023 — only used here for the 🏆 "won that year" badge in the opponent list |
