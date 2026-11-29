(() => {
  "use strict";

  // ---------- Formation: a full 15-man matchday XV, real position counts ----------
  // Positions like Prop/Lock/Flanker/Centre/Wing carry two slots each (real
  // rugby distinguishes loosehead/tighthead, blindside/openside,
  // inside/outside — but players_master.json only tags a generic position
  // per player, not a side), so both slots share the same label and either
  // one you draft for that position can fill either slot.
  const FORMATION = [
    { key: "prop1", label: "Prop", pos: "Prop" },
    { key: "hooker", label: "Hooker", pos: "Hooker" },
    { key: "prop2", label: "Prop", pos: "Prop" },
    { key: "lock1", label: "Lock", pos: "Lock" },
    { key: "lock2", label: "Lock", pos: "Lock" },
    { key: "flanker1", label: "Flanker", pos: "Flanker" },
    { key: "flanker2", label: "Flanker", pos: "Flanker" },
    { key: "no8", label: "Number 8", pos: "Number 8" },
    { key: "scrumhalf", label: "Scrum-half", pos: "Scrum-half" },
    { key: "flyhalf", label: "Fly-half", pos: "Fly-half" },
    { key: "wing1", label: "Wing", pos: "Wing" },
    { key: "centre1", label: "Centre", pos: "Centre" },
    { key: "centre2", label: "Centre", pos: "Centre" },
    { key: "wing2", label: "Wing", pos: "Wing" },
    { key: "fullback", label: "Fullback", pos: "Fullback" },
  ];

  // How the squad panel groups slots into rows — a real team sheet, not a
  // flat list: front row (1-2-3), second row (4-5), back row (6-7-8),
  // half-backs (9-10), back three-quarters in real shirt-number order
  // (11-12-13-14: wing/centre/centre/wing), fullback alone (15).
  const FORMATION_ROWS = [
    ["prop1", "hooker", "prop2"],
    ["lock1", "lock2"],
    ["flanker1", "flanker2", "no8"],
    ["scrumhalf", "flyhalf"],
    ["wing1", "centre1", "centre2", "wing2"],
    ["fullback"],
  ];

  const FLAGS = {
    "New Zealand": "🇳🇿", "South Africa": "🇿🇦", "England": "🏴󠁧󠁢󠁥󠁮󠁧󠁿", "France": "🇫🇷",
    "Ireland": "🇮🇪", "Scotland": "🏴󠁧󠁢󠁳󠁣󠁴󠁿", "Wales": "🏴󠁧󠁢󠁷󠁬󠁳󠁿", "Australia": "🇦🇺",
    "Argentina": "🇦🇷", "Fiji": "🇫🇯", "Georgia": "🇬🇪", "Italy": "🇮🇹",
    "Japan": "🇯🇵", "Samoa": "🇼🇸", "Tonga": "🇹🇴", "Canada": "🇨🇦", "Namibia": "🇳🇦",
    "Romania": "🇷🇴", "Russia": "🇷🇺", "United States": "🇺🇸", "USA": "🇺🇸", "Uruguay": "🇺🇾",
    "Spain": "🇪🇸", "Portugal": "🇵🇹", "Chile": "🇨🇱", "Zimbabwe": "🇿🇼", "Ivory Coast": "🇨🇮",
  };
  const flagFor = (nation) => FLAGS[nation] || "🏉";

  // ---------- Seeded randomness (Daily Challenge) ----------
  // Every visitor needs the SAME "random" pool on a given calendar day —
  // Math.random() can't do that, so the seed is derived from the date
  // string itself (mulberry32: small, fast, good-enough
  // distribution for game content, not cryptographic).
  function hashSeed(str) {
    let h = 1779033703 ^ str.length;
    for (let i = 0; i < str.length; i++) {
      h = Math.imul(h ^ str.charCodeAt(i), 3432918353);
      h = (h << 13) | (h >>> 19);
    }
    return () => {
      h = Math.imul(h ^ (h >>> 16), 2246822507);
      h = Math.imul(h ^ (h >>> 13), 3266489909);
      return (h ^= h >>> 16) >>> 0;
    };
  }
  function mulberry32(seedFn) {
    let a = seedFn();
    return () => {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function todayKey() {
    // Local calendar date, not UTC — "today" should match the player's own
    // clock, the same way a daily puzzle resetting at midnight would.
    const d = new Date();
    return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
  }
  function seededRandom(seedStr) {
    return mulberry32(hashSeed(seedStr));
  }

  // ---------- State ----------
  let PLAYERS = [];          // players_master.json — one row per unique player
  let TEAM_ERAS = [];        // team_eras.json — one row per (nation, year) with roster
  let RWC_HISTORY = {};      // rwc_history.json — real pool + knockout results, 1987-2023
  let HISTORICAL_ELO = {};   // historical_elo.json — real Elo per nation right before each RWC
  let RWC2027 = { pools: {} }; // rwc2027.json — the real 2027 Rugby World Cup pool draw
  let slots = FORMATION.map((f) => ({ ...f, player: null }));
  let currentSpinEra = null; // the (nation, year) the last spin landed on
  let dateChangeUsed = false; // "Change date" — once per whole draft, not once per turn
  let teamChangeUsed = false; // "Change team" — once per whole draft, not once per turn
  let NATION_ELO = {};       // nation -> real current Elo, from rwc2027.json
  let blindMode = false;     // "no stats": ratings hidden, pick lists alphabetical
  let draftMode = "spin";    // "spin" (free play) or "daily" (see Daily Challenge section)
  let dailyPool = [];        // today's 15 x 4 candidates, seeded — see buildDailyPool()
  let dailyPickTiers = [];   // which of the 4 candidates (0=best..3=weakest) was picked per slot
  // Placeholder only, before a squad exists to compute a real Elo from — the
  // moment the draft completes and Explore is opened, team.elo is overwritten
  // with the actual computed squad strength (computeTeam().teamElo). Matches
  // that value's own reference point so an unfilled/mid-draft team doesn't
  // display something wildly out of range in the meantime.
  const TEAM_START_ELO = 1850;
  // The active team's persistent ladder state — survives across many
  // matches (that's the whole point), not reset after one result the way
  // the old campaign object was. savedId is null until "Save team" is used
  // for the first time, after which it's the localStorage key this team
  // re-saves to.
  let team = { name: null, savedId: null, elo: TEAM_START_ELO, matches: [] };
  let lastMatch = null; // the most recently played match, for the result screen
  let currentUser = null; // Supabase auth user, or null when signed out / backend not configured

  // ---------- DOM ----------
  const $ = (id) => document.getElementById(id);
  const screens = {
    home: $("screen-home"),
    how: $("screen-how"),
    ratings: $("screen-ratings"),
    savedTeams: $("screen-saved-teams"),
    draft: $("screen-draft"),
    explore: $("screen-explore"),
    leaderboard: $("screen-leaderboard"),
    end: $("screen-end"),
    dailyResult: $("screen-daily-result"),
  };

  function showScreen(name) {
    Object.values(screens).forEach((s) => s.classList.add("hidden"));
    screens[name].classList.remove("hidden");
    window.scrollTo(0, 0);
  }

  // ---------- Data loading ----------
  async function loadData() {
    const [playersRes, erasRes, historyRes, eloRes, rwc2027Res] = await Promise.all([
      fetch("data/players_master.json"),
      fetch("data/team_eras.json"),
      fetch("data/rwc_history.json"),
      fetch("data/historical_elo.json"),
      fetch("data/rwc2027.json"),
    ]);
    PLAYERS = await playersRes.json();
    TEAM_ERAS = await erasRes.json();
    RWC_HISTORY = await historyRes.json();
    HISTORICAL_ELO = await eloRes.json();
    RWC2027 = await rwc2027Res.json();

    Object.values(RWC2027.pools).flat().forEach((t) => { NATION_ELO[t.nation] = t.elo; });
  }

  function isModern(p) {
    return p.rating_source === "production";
  }

  // ---------- Squad panel: shared team-sheet renderer ----------
  // Used by both the draft screen's squad pane (clickable, to clear a
  // pick) and the campaign screen's squad pane (read-only reference).
  function buildSlotCard(index, clickable) {
    const slot = slots[index];
    const row = document.createElement("div");
    row.className = "slot-row" + (slot.player ? " filled" : "");
    if (slot.player) {
      const p = slot.player;
      const years = (p.world_cups || []).join(", ");
      row.innerHTML = `
        <div class="sr-pos">${slot.label}</div>
        <div class="sr-body">
          <div class="sr-name">${flagFor(p.nation)} ${p.display_name || p.name}</div>
        </div>
        ${blindMode ? "" : `<div class="sr-rating">${p.rating}</div>`}
      `;
      if (clickable) {
        row.title = "Tap to clear this pick";
        row.addEventListener("click", () => {
          slots[index].player = null;
          renderSlots();
          renderPickPane();
        });
      }
    } else {
      row.innerHTML = `
        <div class="sr-pos">${slot.label}</div>
        <div class="sr-body"><span class="sr-empty">Open</span></div>
      `;
    }
    return row;
  }

  function renderSquadInto(containerId, clickable) {
    const el = $(containerId);
    if (!el) return;
    el.innerHTML = "";
    FORMATION_ROWS.forEach((keys) => {
      const rowWrap = document.createElement("div");
      rowWrap.className = "squad-row";
      keys.forEach((key) => {
        const index = slots.findIndex((s) => s.key === key);
        rowWrap.appendChild(buildSlotCard(index, clickable));
      });
      el.appendChild(rowWrap);
    });
  }

  // ---------- Draft screen: squad pane (right) ----------
  function renderSlots() {
    renderSquadInto("slots", true);

    const filled = slots.filter((s) => s.player).length;
    const full = filled === FORMATION.length;
    $("draft-progress").textContent = `${filled} / ${FORMATION.length}`;
    $("mode-buttons").classList.toggle("hidden", !full);
    updateSpinButtonStates();
    updateTeamPreview();
  }

  // "Change date"/"Change team" are each a one-time adjustment for the whole
  // draft, not per turn — use "Change date" on turn 2 and it's gone for good,
  // independent of "Change team", which stays available until you use it too.
  function updateSpinButtonStates() {
    const full = slots.every((s) => s.player);
    $("btn-spin-all").disabled = full;
    $("btn-spin-date").disabled = full || !currentSpinEra || dateChangeUsed;
    $("btn-spin-team").disabled = full || !currentSpinEra || teamChangeUsed;
  }

  function updateTeamPreview() {
    const filled = slots.filter((s) => s.player);
    const preview = $("team-preview");
    if (filled.length === 0) {
      preview.textContent = "";
      return;
    }
    // Daily Challenge hides the running rating too — watching the average
    // move after each pick would let you reverse-engineer whether that pick
    // was good, defeating the whole "no numbers, go with what you know" point.
    if (blindMode || draftMode === "daily") {
      preview.textContent = `${filled.length}/${FORMATION.length} filled`;
      return;
    }
    const { teamRating } = computeTeam();
    preview.textContent = `Squad rating so far: ${teamRating} · ${filled.length}/${FORMATION.length} filled`;
  }

  // ---------- Draft screen: pick pane (left) ----------
  function openSlotPositions() {
    return new Set(slots.filter((s) => !s.player).map((s) => s.pos));
  }

  function eraCandidates(filterFn) {
    const open = openSlotPositions();
    return TEAM_ERAS.filter((e) => e.roster.some((r) => open.has(r.position)) && filterFn(e));
  }

  function pickRandom(arr) {
    return arr[Math.floor(Math.random() * arr.length)];
  }

  function spinAll() {
    const candidates = eraCandidates(() => true);
    if (candidates.length === 0) return;
    currentSpinEra = pickRandom(candidates);
    renderSlots();
    renderPickPane();
  }

  function spinChangeDate() {
    if (!currentSpinEra || dateChangeUsed) return;
    const nation = currentSpinEra.nation;
    let candidates = eraCandidates((e) => e.nation === nation && e.year !== currentSpinEra.year);
    if (candidates.length === 0) candidates = eraCandidates((e) => e.nation === nation);
    if (candidates.length === 0) return;
    currentSpinEra = pickRandom(candidates);
    dateChangeUsed = true;
    updateSpinButtonStates();
    renderPickPane();
  }

  function spinChangeTeam() {
    if (!currentSpinEra || teamChangeUsed) return;
    const year = currentSpinEra.year;
    let candidates = eraCandidates((e) => e.year === year && e.nation !== currentSpinEra.nation);
    if (candidates.length === 0) candidates = eraCandidates((e) => e.year === year);
    if (candidates.length === 0) return;
    currentSpinEra = pickRandom(candidates);
    teamChangeUsed = true;
    updateSpinButtonStates();
    renderPickPane();
  }

  function renderPickPane() {
    const content = $("pick-content");
    const open = openSlotPositions();

    if (open.size === 0) {
      content.innerHTML = `<p class="pick-empty">Squad complete — pick a mode below to start your run.</p>`;
      return;
    }
    if (!currentSpinEra) {
      content.innerHTML = `<p class="pick-empty">Hit "Respin all" to land on a random nation and World Cup.</p>`;
      return;
    }

    const era = currentSpinEra;
    const playersByName = new Map(PLAYERS.map((p) => [p.name, p]));
    // A multi-position player (e.g. Pieter-Steph du Toit, eligible at
    // Flanker/Lock/Number 8) shows up in era.roster once per eligible
    // position — once they're in the squad under ONE of those, they must
    // not also be pickable into a different still-open slot.
    const alreadyPicked = new Set(
      slots.filter((s) => s.player).map((s) => `${s.player.name}|${s.player.nation}`)
    );

    // Override with the era-specific position (r.position), not the player's
    // global primary position — a player can be eligible here under a
    // different slot than the one players_master picked as their primary
    // (e.g. undifferentiated "Back row" appearances, or genuine utility
    // players like a Centre/Fullback).
    const rows = era.roster
      .filter((r) => open.has(r.position))
      .map((r) => {
        const p = playersByName.get(r.name);
        return p ? { ...p, position: r.position } : null;
      })
      .filter(Boolean)
      .filter((p) => !alreadyPicked.has(`${p.name}|${p.nation}`))
      .sort(blindMode
        ? (a, b) => (a.display_name || a.name).localeCompare(b.display_name || b.name)
        : (a, b) => b.rating - a.rating);

    content.innerHTML = "";
    const heading = document.createElement("div");
    heading.className = "spin-era-heading";
    heading.innerHTML = `
      <div class="se-name">${flagFor(era.nation)} ${era.nation} ${era.year}</div>
      <div class="se-sub">Pick anyone below to fill that position in your XV</div>
    `;
    content.appendChild(heading);

    const list = document.createElement("div");
    list.className = "picker-list";
    rows.forEach((p) => {
      const row = document.createElement("div");
      row.className = "pick-row";
      const years = (p.world_cups || []).join(", ") || (isModern(p) ? "2018–2025" : "");
      row.innerHTML = `
        <div class="pr-left">
          <div class="pr-name">${flagFor(p.nation)} ${p.display_name || p.name}</div>
          <div class="pr-meta">${p.position} · ${p.nation} <span class="squad-tag">· ${years}</span></div>
        </div>
        ${blindMode ? "" : `<div class="pr-rating">${p.rating}</div>`}
      `;
      row.addEventListener("click", () => {
        const slot = slots.find((s) => !s.player && s.pos === p.position);
        if (!slot) return;
        slot.player = p;
        // Each slot comes from its own spin — landing on a squad doesn't
        // let you clean out multiple positions from it in a row, so
        // picking always resets to "spin again" rather than staying put.
        currentSpinEra = null;
        renderSlots();
        renderPickPane();
      });
      list.appendChild(row);
    });
    content.appendChild(list);
  }

  // ---------- Ratings browser ----------
  function renderRatingsList(filterText) {
    const q = filterText.trim().toLowerCase();
    const list = PLAYERS
      .filter((p) => !q || (p.display_name || p.name).toLowerCase().includes(q) || p.nation.toLowerCase().includes(q) || p.position.toLowerCase().includes(q))
      .sort((a, b) => b.rating - a.rating)
      .slice(0, 200);

    const el = $("ratings-list");
    el.innerHTML = "";
    list.forEach((p) => {
      const years = (p.world_cups || []).join(", ") || (isModern(p) ? "2018–2025" : "");
      const positions = (p.positions || [p.position]).join(" / ");
      const row = document.createElement("div");
      row.className = "pick-row";
      row.innerHTML = `
        <div class="pr-left">
          <div class="pr-name">${flagFor(p.nation)} ${p.display_name || p.name}</div>
          <div class="pr-meta">${positions} · ${p.nation} · ${years}</div>
        </div>
        <div class="pr-rating">${p.rating}</div>
      `;
      el.appendChild(row);
    });
  }

  // ---------- Team rating / chemistry ----------
  // A player capped by the same nation across several World Cups (very
  // common for a genuine international) used to add a separate squad-tier
  // bonus PER overlapping tournament year, so a real elite core (e.g. 5
  // Springboks who shared both the 2019 and 2023 squads) could stack an
  // 80-point chemistry bonus — enough to blow through the rating ceiling
  // on its own, regardless of the actual picks. CHEMISTRY_CAP is the fix:
  // chemistry can meaningfully swing a team, it can no longer swamp it.
  const CHEMISTRY_CAP = 12;

  // Chemistry is worth more when it's stacking real elite nations than when
  // it's stacking weaker ones — 3 Fiji picks (Elo ~2046) shouldn't buy the
  // same swing as 3 New Zealand picks (Elo ~2432). Factor is a straight
  // linear scale of that nation's real current Elo between CHEM_ELO_FLOOR
  // (weakest tracked tier) and CHEM_ELO_CEIL (South Africa, the strongest),
  // clamped to [CHEM_FACTOR_MIN, CHEM_FACTOR_MAX]. Untracked nations (no
  // real Elo data) fall back to a low-mid value rather than 0 or full credit.
  const CHEM_ELO_FLOOR = 1400;
  const CHEM_ELO_CEIL = 2550;
  const CHEM_FACTOR_MIN = 0.35;
  const CHEM_FACTOR_MAX = 1.25;
  const CHEM_ELO_FALLBACK = 1450;

  function chemistryStrengthFactor(nation) {
    const elo = NATION_ELO[nation] ?? CHEM_ELO_FALLBACK;
    const t = clamp((elo - CHEM_ELO_FLOOR) / (CHEM_ELO_CEIL - CHEM_ELO_FLOOR), 0, 1);
    return CHEM_FACTOR_MIN + t * (CHEM_FACTOR_MAX - CHEM_FACTOR_MIN);
  }

  function chemistryBonus(filledSlots) {
    const nationCounts = {};
    const squadCounts = {};
    filledSlots.forEach((s) => {
      const p = s.player;
      nationCounts[p.nation] = (nationCounts[p.nation] || 0) + 1;
      (p.world_cups || []).forEach((y) => {
        const key = `${p.nation}|${y}`;
        squadCounts[key] = (squadCounts[key] || 0) + 1;
      });
    });
    const nationTier = { 1: 0, 2: 1, 3: 2, 4: 4, 5: 6, 6: 8 };
    const squadTier = { 1: 0, 2: 1, 3: 3, 4: 5, 5: 7 };
    let bonus = 0;
    Object.entries(nationCounts).forEach(([nation, c]) => {
      bonus += (nationTier[Math.min(c, 6)] ?? 8) * chemistryStrengthFactor(nation);
    });
    Object.entries(squadCounts).forEach(([key, c]) => {
      const nation = key.split("|")[0];
      bonus += (squadTier[Math.min(c, 5)] ?? 9) * chemistryStrengthFactor(nation);
    });
    return Math.min(bonus, CHEMISTRY_CAP);
  }

  // Individual ratings run ~59-98 (mean 73, bell-curved — see data/build_squads_final.py).
  // Calibrated against two real reference points: a typical unoptimized
  // team (~73.5 avg, ~0 chemistry) should sit mid-table with the weaker
  // real nations (~1850 Elo, between Wales and Georgia); a fully optimized
  // best-possible team (rating ceiling, near-max chemistry) should be able
  // to edge out even South Africa (2543 Elo), the strongest team in the
  // campaign ladder.
  const TEAM_RATING_CEIL = 98; // matches the individual player ceiling
  const ELO_REF_RATING = 73.5;
  const ELO_REF_VALUE = 1850;
  const ELO_PER_RATING_POINT = 29;

  function computeTeam() {
    const filled = slots.filter((s) => s.player);
    const n = FORMATION.length;
    const avg = filled.reduce((sum, s) => sum + s.player.rating, 0) / filled.length;
    const bonus = filled.length === n ? chemistryBonus(filled) : chemistryBonus(filled) * (filled.length / n);
    const teamRating = Math.min(TEAM_RATING_CEIL, Math.round(avg + bonus));
    const teamElo = Math.round(ELO_REF_VALUE + (teamRating - ELO_REF_RATING) * ELO_PER_RATING_POINT);
    return { teamRating, teamElo, chemBonus: Math.round(bonus) };
  }

  // ---------- Match simulation (mirrors ELOR/functions.py Probability()) ----------
  function winProbability(eloA, eloB) {
    return 1 / (1 + Math.pow(10, (eloB - eloA) / 400));
  }

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  // Real rugby scores are built from penalties/drop goals (3), tries (5),
  // and converted tries (7) — no combination of those ever sums to 1, 2, or
  // 4. A freely-random score can and does land on one of those ~1% of the
  // time, which reads as an obvious "that's not a real rugby score" tell
  // the moment it shows up. Snapping to the nearest achievable total (5 or
  // 3 are equidistant from 4, so that one's a coin flip) fixes it without
  // disturbing the tuned overall distribution — this only ever touches
  // that ~1%.
  function nearestValidScore(n) {
    if (n <= 0) return 0;
    if (n === 1 || n === 2) return 3;
    if (n === 4) return Math.random() < 0.5 ? 3 : 5;
    return n;
  }

  function randNormal(mean, std) {
    const u = 1 - Math.random(); // (0,1] -- Math.random() can return exactly 0, which log() can't take
    const v = Math.random();
    const z = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    return mean + z * std;
  }

  // marginScale < 1 tightens the score margin without touching who wins —
  // used for knockout-stage matches (see resolveBracketMatch), where a real
  // team that's earned a bracket slot tends to play tighter, more
  // error-averse rugby than a random pool mismatch would suggest, even
  // against a big favorite.
  function simulateMatch(myElo, oppElo, marginScale = 1) {
    const MAX_MARGIN = 50; // real test-match blowouts rarely exceed this
    // The winner is drawn directly from winProbability() — the same number
    // shown on screen — so a displayed 33% really does win ~33% of the time.
    // (Previously the outcome came from an independent margin-based model
    // that didn't line up with the displayed logistic probability: a
    // displayed 33% actually won only ~21% of simulated matches.) The Elo
    // gap still drives how believable the final score margin looks, it just
    // no longer also decides who wins — marginScale never touches this.
    const won = Math.random() < winProbability(myElo, oppElo);
    // Margin noise used to be Math.abs(randNormal(...)) — always POSITIVE,
    // so it only ever inflated the margin, never shrank it. That gave even
    // a dead-even matchup (Elo gap 0) an artificial ~9-point floor, and a
    // modest 200-point gap (a good, not extraordinary, draft) averaged a
    // 22-point blowout. Signed noise lets a big favorite occasionally
    // scrape home by a converted try, and lets an even matchup actually
    // play out close, instead of every match reading as a rout. Divisor
    // raised 14 -> 22 so the margin scales more gently with the Elo gap —
    // verified: a 200-gap match now averages a 9.7-point win (was 22.3), a
    // dead-even match averages 3.7 (was 9.0) with 88% finishing under 10,
    // and 40+ point routs stay rare (<1%) until the gap is genuinely huge
    // (700+, e.g. a maxed-out draft against a real minnow). A World Cup
    // knockout matchup can easily HIT that kind of gap (a strong drafted
    // squad against a real team's Elo that year), which read as
    // unrealistic blowouts (67-29 in a Quarterfinal) for what should feel
    // like a tense, high-stakes knockout match — marginScale=0.6 there
    // brings a 600-gap match's average margin from 27 down to 16, and
    // effectively zeroes out 40+ routs, without changing the win/loss odds.
    const expectedMarginMag = clamp((Math.abs(myElo - oppElo) / 22) * marginScale, 0, MAX_MARGIN);
    const marginMag = clamp(Math.round(expectedMarginMag + randNormal(0, 8 * marginScale)), 1, MAX_MARGIN);
    // The losing side's score used to be a FLAT 6-24 (equally likely to be
    // 6 as 24), which put too many close matches — the ones the margin fix
    // above was supposed to make competitive-looking — into unrealistic
    // single-digit/low-teens final scores (7-8, 9-8). Real Test rugby
    // between two good sides typically totals 40-60+ combined; a normal
    // distribution centered higher gets there — verified against real
    // current Elo (New Zealand vs France, a 100-point gap): average
    // combined score 44, with results like 24-23, 26-25, 37-20.
    const loserBase = clamp(Math.round(randNormal(19, 7)), 3, 45);
    let myScore, oppScore;
    if (won) {
      oppScore = loserBase;
      myScore = oppScore + marginMag;
    } else {
      myScore = loserBase;
      oppScore = myScore + marginMag;
    }
    return { myScore: nearestValidScore(myScore), oppScore: nearestValidScore(oppScore), won };
  }

  // ---------- Opponents: any current nation, or any real past team-era ----------
  function buildOpponentList() {
    const opponents = [];
    Object.values(RWC2027.pools).flat().forEach((t) => {
      opponents.push({
        id: `current|${t.nation}`, nation: t.nation, year: null, elo: t.elo, isCurrent: true,
      });
    });
    Object.entries(HISTORICAL_ELO).forEach(([year, byNation]) => {
      Object.entries(byNation).forEach(([nation, elo]) => {
        opponents.push({
          id: `hist|${year}|${nation}`, nation, year, elo, isCurrent: false,
          wonThatYear: RWC_HISTORY[year]?.champion === nation,
        });
      });
    });
    return opponents;
  }

  // ---------- Elo ladder ----------
  const ELO_K_FACTOR = 32; // standard chess-style K; one result can move ~32 points at a coin-flip Elo gap
  function eloDelta(myElo, oppElo, won) {
    const expected = winProbability(myElo, oppElo);
    const actual = won ? 1 : 0;
    return Math.round(ELO_K_FACTOR * (actual - expected));
  }

  // Where team's Elo would rank if slotted into the real current 26-nation
  // table — opponents you've played never move (see playMatch), so this is
  // always your team measured against a stable, real-world yardstick.
  function leaderboardRank(elo) {
    const table = Object.values(RWC2027.pools).flat()
      .map((t) => ({ nation: t.nation, elo: t.elo }))
      .sort((a, b) => b.elo - a.elo);
    let rank = table.findIndex((t) => elo >= t.elo);
    if (rank === -1) rank = table.length;
    const above = rank > 0 ? table[rank - 1] : null;
    const below = rank < table.length ? table[rank] : null;
    return { rank: rank + 1, total: table.length + 1, above, below };
  }

  function teamStatusText() {
    const { rank, total, above, below } = leaderboardRank(team.elo);
    let context = "";
    if (above && below) context = `, between ${above.nation} and ${below.nation}`;
    else if (below) context = `, just ahead of ${below.nation}`;
    else if (above) context = `, just behind ${above.nation}`;
    return `${team.name || "Unsaved Team"} · Elo ${team.elo} · Ranked #${rank} of ${total}${context}`;
  }

  // ---------- World ranking (leaderboard) ----------
  // Emphasis form: your team in the accent hue, every real nation in a
  // neutral muted tone — the story is "where does YOUR team sit," not
  // "compare 26 nations," so this deliberately isn't a categorical palette.
  // Bar scale is NOT zero-based: Elo is an interval scale (no meaningful
  // zero, like temperature), so truncating to the data's real range is the
  // honest choice here, not the misleading move it would be for a ratio
  // scale like revenue or counts — a 100-point Elo gap is a real, visible
  // difference in win probability and should read as one.
  function renderLeaderboardScreen() {
    const realTable = Object.values(RWC2027.pools).flat()
      .map((t) => ({ nation: t.nation, elo: t.elo, isYou: false }));
    const entries = [...realTable, { nation: team.name || "Your Team", elo: team.elo, isYou: true }]
      .sort((a, b) => b.elo - a.elo);

    const values = entries.map((e) => e.elo);
    const scaleMin = Math.min(...values) - 40; // headroom so the lowest bar isn't a bare sliver
    const scaleMax = Math.max(...values) + 20;
    const scaleSpan = scaleMax - scaleMin;

    const list = $("leaderboard-list");
    list.innerHTML = "";
    entries.forEach((e, i) => {
      const pct = clamp(((e.elo - scaleMin) / scaleSpan) * 100, 3, 100);
      const row = document.createElement("div");
      row.className = "leaderboard-row" + (e.isYou ? " is-you" : "");
      row.innerHTML = `
        <span class="lb-rank">${i + 1}</span>
        <span class="lb-flag">${e.isYou ? "🏉" : flagFor(e.nation)}</span>
        <span class="lb-bar-wrap">
          <span class="lb-name">${e.nation}</span>
          <span class="lb-track"><span class="lb-fill" style="width:${pct}%"></span></span>
          <span class="lb-value">${Math.round(e.elo)}</span>
        </span>
      `;
      list.appendChild(row);
    });

    renderGlobalLeaderboard();
  }

  // Real cross-user ranking -- only possible once teams live in a shared
  // backend, not localStorage. Section stays hidden with nothing rendered
  // into it when no backend is configured, rather than showing an empty
  // "leaderboard" that implies a feature exists when it can't yet.
  async function renderGlobalLeaderboard() {
    const section = $("global-leaderboard-section");
    if (!backendReady()) {
      section.classList.add("hidden");
      return;
    }
    section.classList.remove("hidden");
    const list = $("global-leaderboard-list");
    list.innerHTML = `<p class="pick-empty">Loading...</p>`;
    try {
      const rows = await window.UndefeatedBackend.remoteLoadPublicLeaderboard(50);
      list.innerHTML = "";
      if (rows.length === 0) {
        list.innerHTML = `<p class="pick-empty">No teams saved yet — be the first.</p>`;
        return;
      }
      rows.forEach((r, i) => {
        const row = document.createElement("div");
        row.className = "pick-row";
        row.innerHTML = `
          <div class="pr-left">
            <div class="pr-name">${i + 1}. ${r.name}</div>
          </div>
          <span class="pr-meta">Elo ${r.elo}</span>
        `;
        list.appendChild(row);
      });
    } catch (err) {
      list.innerHTML = `<p class="pick-empty">Couldn't load the global leaderboard right now.</p>`;
      console.error("Global leaderboard load failed:", err);
    }
  }

  // ---------- Explore screen ----------
  function renderExploreScreen() {
    $("team-status").textContent = teamStatusText();

    const q = $("explore-search").value.trim().toLowerCase();
    const opponents = buildOpponentList()
      .filter((o) => !q
        || o.nation.toLowerCase().includes(q)
        || (o.year && String(o.year).includes(q))
        || (o.isCurrent && "current".includes(q)))
      .sort((a, b) => b.elo - a.elo)
      .slice(0, 300);

    const list = $("explore-list");
    list.innerHTML = "";
    opponents.forEach((o) => {
      const row = document.createElement("div");
      row.className = "pick-row";
      const label = o.isCurrent ? "current" : `${o.year}${o.wonThatYear ? " 🏆" : ""}`;
      row.innerHTML = `
        <div class="pr-left">
          <div class="pr-name">${flagFor(o.nation)} ${o.nation}</div>
          <div class="pr-meta">${label}</div>
        </div>
        <div class="pr-rating">${Math.round(o.elo)}</div>
      `;
      row.addEventListener("click", () => playMatch(o));
      list.appendChild(row);
    });
  }

  function playMatch(opponent) {
    const result = simulateMatch(team.elo, opponent.elo);
    const delta = eloDelta(team.elo, opponent.elo, result.won);
    const eloBefore = team.elo;
    const eloAfter = eloBefore + delta;
    lastMatch = { opponent, result, delta, eloBefore, eloAfter };
    team.elo = eloAfter;
    team.matches.push({
      nation: opponent.nation, year: opponent.year, oppElo: opponent.elo,
      myScore: result.myScore, oppScore: result.oppScore, won: result.won,
      eloBefore, eloAfter, delta, timestamp: Date.now(),
    });
    // Auto-persist an already-named team after every match so ladder
    // progress survives a refresh without requiring a manual re-save each
    // time — an unsaved (never-named) team still just lives in memory
    // until "Save team" is used for the first time. Not awaited: the result
    // screen shouldn't wait on a network round-trip, and a failed
    // background save here isn't worth surfacing an error for.
    if (team.savedId) persistTeam().catch((err) => console.error("Auto-save failed:", err));
    renderEndScreen();
    showScreen("end");
  }

  function renderEndScreen() {
    $("save-team-form").classList.add("hidden");
    const { opponent, result, delta, eloAfter } = lastMatch;
    const title = $("end-title");
    const subtitle = $("end-subtitle");
    const oppLabel = opponent.isCurrent ? `${opponent.nation}` : `${opponent.year} ${opponent.nation}`;
    title.textContent = result.won ? "WIN" : "LOSS";
    title.style.color = result.won ? "var(--win)" : "var(--loss)";
    subtitle.textContent = `Your XV ${result.won ? "beat" : "lost to"} ${oppLabel} ${result.myScore}–${result.oppScore}. `
      + `Elo ${delta >= 0 ? "+" : ""}${delta} → ${eloAfter}.`;

    const log = $("end-log");
    log.innerHTML = "";
    const narrative = document.createElement("div");
    narrative.className = "log-narrative";
    narrative.textContent = teamStatusText();
    log.appendChild(narrative);

    const row = document.createElement("div");
    row.className = "result-row " + (result.won ? "win" : "loss");
    row.innerHTML = `
      <span class="rr-tag">${result.won ? "Win" : "Loss"}</span>
      <span>Your XV vs ${flagFor(opponent.nation)} ${oppLabel}</span>
      <span>${result.myScore}–${result.oppScore}</span>
    `;
    log.appendChild(row);
  }

  // ---------- Auth ----------
  // Everything below checks isBackendConfigured() before touching the
  // network -- with config.js left blank (no Supabase project set up yet)
  // this whole section is inert and every save/load call falls back to
  // localStorage, same as v2. Nothing here is required for the app to work.
  const backendReady = () => window.UndefeatedBackend?.isBackendConfigured();

  function renderAccountBar() {
    const status = $("account-status");
    const btn = $("btn-account");
    if (!backendReady()) {
      status.textContent = "Playing without an account — teams save to this browser only.";
      btn.classList.add("hidden");
      return;
    }
    btn.classList.remove("hidden");
    if (currentUser) {
      status.textContent = `Signed in as ${currentUser.email}`;
      btn.textContent = "Sign out";
    } else {
      status.textContent = "Sign in to save your teams and streak across devices.";
      btn.textContent = "Sign in";
    }
  }

  async function initAuth() {
    if (!backendReady()) {
      renderAccountBar();
      return;
    }
    currentUser = (await window.UndefeatedBackend.getSession())?.user || null;
    renderAccountBar();
    window.UndefeatedBackend.onAuthStateChange((session) => {
      currentUser = session?.user || null;
      renderAccountBar();
      $("signin-form").classList.add("hidden");
    });
  }

  async function sendMagicLink(email) {
    const status = $("signin-status");
    status.textContent = "Sending...";
    status.className = "signin-status";
    try {
      await window.UndefeatedBackend.signInWithMagicLink(email);
      status.textContent = "Check your email for a sign-in link.";
      status.className = "signin-status ok";
    } catch (err) {
      status.textContent = err.message || "Couldn't send that — try again.";
      status.className = "signin-status error";
    }
  }

  // ---------- Save / load teams (backend when signed in, else browser-local) ----------
  const SAVE_KEY = "undefeatedxv_v2_teams";

  // "Using the backend" means signed in AND a project is configured — an
  // anonymous visitor always gets the localStorage path, even if the site
  // itself has a backend set up for people who choose to sign in.
  const usingBackend = () => backendReady() && currentUser;

  function loadLocalTeams() {
    try {
      return JSON.parse(localStorage.getItem(SAVE_KEY) || "[]");
    } catch {
      return [];
    }
  }

  function writeLocalTeams(teams) {
    localStorage.setItem(SAVE_KEY, JSON.stringify(teams));
  }

  async function loadSavedTeams() {
    if (usingBackend()) return window.UndefeatedBackend.remoteLoadTeams(currentUser.id);
    return loadLocalTeams();
  }

  async function persistTeam() {
    const record = {
      id: team.savedId,
      name: team.name,
      elo: team.elo,
      matches: team.matches,
      // Store just enough to rebuild each slot: its key and the player's
      // identity — the full player record (rating etc.) is re-looked-up
      // from PLAYERS on load, so a save never goes stale against the
      // current data even if ratings get retuned later.
      slots: slots.map((s) => ({ key: s.key, name: s.player?.name, nation: s.player?.nation })),
    };
    if (usingBackend()) {
      // A brand-new team has a local placeholder id ("t_<timestamp>") until
      // the first remote save returns a real row id -- swap it in so every
      // save after this one updates the same row instead of inserting again.
      const realId = await window.UndefeatedBackend.remoteSaveTeam(currentUser.id, record);
      team.savedId = realId;
      return;
    }
    record.savedAt = Date.now();
    const teams = loadLocalTeams();
    const idx = teams.findIndex((t) => t.id === record.id);
    if (idx === -1) teams.push(record); else teams[idx] = record;
    writeLocalTeams(teams);
  }

  async function deleteSavedTeam(id) {
    if (usingBackend()) {
      await window.UndefeatedBackend.remoteDeleteTeam(currentUser.id, id);
      return;
    }
    writeLocalTeams(loadLocalTeams().filter((x) => x.id !== id));
  }

  // Native prompt()/alert() turned out unreliable for this — no visible
  // feedback if a browser silently blocks a repeated dialog, and an empty
  // submission (blank input, hit Enter/OK) fails with zero indication why,
  // which reads as "the button just doesn't work." An inline form/button
  // avoids native dialogs entirely and always shows something happened.
  async function saveTeam() {
    if (!team.savedId) {
      const form = $("save-team-form");
      form.classList.remove("hidden");
      const input = $("save-team-name-input");
      input.value = team.name || "";
      input.focus();
      return;
    }
    await persistTeam();
    flashSaveConfirmation();
  }

  async function confirmSaveTeamName() {
    const name = $("save-team-name-input").value.trim();
    if (!name) {
      $("save-team-name-input").focus();
      return;
    }
    team.name = name;
    team.savedId = `t_${Date.now()}`;
    await persistTeam();
    $("save-team-form").classList.add("hidden");
    renderEndScreen(); // refresh the displayed team name in the log
    flashSaveConfirmation();
  }

  function flashSaveConfirmation() {
    const btn = $("btn-save-team");
    const original = btn.textContent;
    btn.textContent = "Saved ✓";
    btn.disabled = true;
    setTimeout(() => {
      btn.textContent = original;
      btn.disabled = false;
    }, 1500);
  }

  async function renderSavedTeamsList() {
    const list = $("saved-teams-list");
    list.innerHTML = `<p class="pick-empty">Loading...</p>`;
    const teams = (await loadSavedTeams()).sort((a, b) => b.savedAt - a.savedAt);
    list.innerHTML = "";
    if (teams.length === 0) {
      list.innerHTML = `<p class="pick-empty">No saved teams yet — build one and hit "Save team" after a match.</p>`;
      return;
    }
    teams.forEach((t) => {
      const wins = t.matches.filter((m) => m.won).length;
      const row = document.createElement("div");
      row.className = "pick-row";
      row.innerHTML = `
        <div class="pr-left">
          <div class="pr-name">${t.name}</div>
          <div class="pr-meta">Elo ${t.elo} · ${wins}-${t.matches.length - wins} · ${t.matches.length} match${t.matches.length === 1 ? "" : "es"}</div>
        </div>
        <button class="btn-ghost-small" data-delete="${t.id}">Delete</button>
      `;
      row.querySelector(".pr-left").addEventListener("click", () => loadTeam(t.id));
      row.querySelector("[data-delete]").addEventListener("click", async (e) => {
        e.stopPropagation();
        if (!confirm(`Delete "${t.name}"? This can't be undone.`)) return;
        await deleteSavedTeam(t.id);
        renderSavedTeamsList();
      });
      list.appendChild(row);
    });
  }

  async function loadTeam(id) {
    const record = (await loadSavedTeams()).find((t) => t.id === id);
    if (!record) return;
    const playersByKey = new Map(PLAYERS.map((p) => [`${p.name}|${p.nation}`, p]));
    slots = FORMATION.map((f) => {
      const saved = record.slots.find((s) => s.key === f.key);
      const player = saved ? playersByKey.get(`${saved.name}|${saved.nation}`) : null;
      return { ...f, player: player || null };
    });
    team = { name: record.name, savedId: record.id, elo: record.elo, matches: record.matches };
    renderSlots();
    showScreen("explore");
    renderExploreScreen();
  }

  // ---------- Daily Challenge ----------
  // Same 15-slot formation, but instead of spinning/searching the whole
  // dataset, each slot offers exactly 4 real candidates — one sampled from
  // each of 4 rating bands (top ~8%, next ~17%, next ~30%, bottom ~45%) so
  // every pick is a real decision, not "4 near-clones." Seeded by the
  // calendar date, so every visitor gets the exact same 60 candidates
  // (15 slots x 4) on a given day — deterministic, no server needed to keep
  // it fair. Score = the same computeTeam() formula used everywhere else,
  // so it's comparable across players with zero match-simulation randomness.
  const DAILY_KEY = "undefeatedxv_v2_daily";
  const DAILY_EPOCH = new Date(2026, 7, 1); // Aug 1, 2026 = Day 1

  function dailyDayNumber() {
    const now = new Date();
    const today = new Date(now.getFullYear(), now.getMonth(), now.getDate());
    return Math.round((today - DAILY_EPOCH) / 86400000) + 1;
  }

  function loadLocalDailyStore() {
    try {
      return JSON.parse(localStorage.getItem(DAILY_KEY) || "{}");
    } catch {
      return {};
    }
  }
  function writeLocalDailyStore(store) {
    localStorage.setItem(DAILY_KEY, JSON.stringify(store));
  }

  async function loadDailyStore() {
    if (usingBackend()) return window.UndefeatedBackend.remoteLoadDailyStore(currentUser.id, todayKey());
    return loadLocalDailyStore();
  }

  // `store` already has today's entry folded into `store.history[key]` (and,
  // for the local path only, `streak`/`bestScore`/`lastPlayedDate`
  // recomputed) by the caller -- the backend path only needs today's row,
  // since streak/bestScore are derived fresh from `daily_entries` on every
  // load rather than stored.
  async function saveDailyStore(store, key, entry) {
    if (usingBackend()) {
      await window.UndefeatedBackend.remoteSaveDailyEntry(currentUser.id, key, entry);
      return;
    }
    writeLocalDailyStore(store);
  }

  function buildDailyPool() {
    const rng = seededRandom(`daily|${todayKey()}`);
    const usedKeys = new Set();
    return FORMATION.map((slot) => {
      const eligible = PLAYERS.filter((p) => (p.positions || [p.position]).includes(slot.pos))
        .sort((a, b) => b.rating - a.rating);
      const n = eligible.length;
      const bandBounds = [0, Math.max(1, Math.floor(n * 0.08)), Math.max(2, Math.floor(n * 0.25)), Math.max(3, Math.floor(n * 0.55)), n];
      const candidates = [];
      for (let b = 0; b < 4; b++) {
        const lo = bandBounds[b], hi = Math.max(bandBounds[b + 1], lo + 1);
        const band = eligible.slice(lo, hi).filter((p) => !usedKeys.has(`${p.name}|${p.nation}`));
        const pool = band.length ? band : eligible.filter((p) => !usedKeys.has(`${p.name}|${p.nation}`));
        const pick = pool[Math.floor(rng() * pool.length)];
        candidates.push(pick);
        usedKeys.add(`${pick.name}|${pick.nation}`);
      }
      return { slotKey: slot.key, slotLabel: slot.label, candidates };
    });
  }

  // Same nation for every player that day (seeded off the date, like the
  // candidate pool). Restricted to the middle third of the real current
  // table by Elo, not the full range — a uniformly random opponent let the
  // draw decide the result more than the draft did (South Africa/NZ at the
  // top are a near-auto-loss no matter how well you draft; Canada/Romania
  // at the bottom are a near-auto-win no matter how badly you draft). The
  // middle band is still 8 different real nations, so the puzzle still
  // varies day to day, but every day is a comparably fair test of the
  // squad you actually built.
  function dailyOpponentPool() {
    const nations = Object.values(RWC2027.pools).flat().slice().sort((a, b) => a.elo - b.elo);
    const third = Math.floor(nations.length / 3);
    return nations.slice(third, nations.length - third);
  }

  function dailyOpponent() {
    const rng = seededRandom(`daily-opp|${todayKey()}`);
    const pool = dailyOpponentPool();
    return pool[Math.floor(rng() * pool.length)];
  }

  function renderDailyOpponentBanner() {
    const opp = dailyOpponent();
    $("daily-opponent-banner").innerHTML =
      `Today's opponent: <strong>${flagFor(opp.nation)} ${opp.nation}</strong> <span class="dob-elo">(Elo ${opp.elo})</span>`;
    $("daily-opponent-banner").classList.remove("hidden");
  }

  async function startDailyChallenge() {
    // The pick itself is ALWAYS blind here (renderDailyPickPane never shows
    // a rating, regardless of this flag — that's the whole mode) but the
    // reveal on the result screen should show them, via buildSlotCard's own
    // blindMode check. blindMode is a free-play home-screen toggle that
    // persists across the whole session, so a prior blind free-play draft
    // could otherwise leak into here and hide ratings on the reveal too.
    blindMode = false;
    const key = todayKey();
    const store = await loadDailyStore();
    if (store.history && store.history[key]) {
      await renderDailyResultScreen(store.history[key]);
      showScreen("dailyResult");
      return;
    }
    draftMode = "daily";
    slots = FORMATION.map((f) => ({ ...f, player: null }));
    dailyPickTiers = new Array(FORMATION.length).fill(null);
    dailyPool = buildDailyPool();
    $("spin-controls").classList.add("hidden");
    renderDailyOpponentBanner();
    renderSlots();
    renderDailyPickPane();
    showScreen("draft");
  }

  function renderDailyPickPane() {
    const content = $("pick-content");
    const slotIndex = slots.findIndex((s) => !s.player);
    if (slotIndex === -1) {
      finishDailyChallenge().catch((err) => console.error("Failed to finish Daily Challenge:", err));
      return;
    }
    const dayData = dailyPool[slotIndex];
    content.innerHTML = "";
    const heading = document.createElement("div");
    heading.className = "spin-era-heading";
    heading.innerHTML = `
      <div class="se-name">Daily Challenge · ${dayData.slotLabel}</div>
      <div class="se-sub">No ratings shown — go with who you'd actually pick. Revealed at the end.</div>
    `;
    content.appendChild(heading);

    const list = document.createElement("div");
    list.className = "picker-list";
    dayData.candidates.forEach((p, tier) => {
      const row = document.createElement("div");
      row.className = "pick-row";
      const years = (p.world_cups || []).join(", ") || (isModern(p) ? "2018–2025" : "");
      row.innerHTML = `
        <div class="pr-left">
          <div class="pr-name">${flagFor(p.nation)} ${p.display_name || p.name}</div>
          <div class="pr-meta">${p.position} · ${p.nation} <span class="squad-tag">· ${years}</span></div>
        </div>
      `;
      row.addEventListener("click", () => {
        slots[slotIndex].player = p;
        dailyPickTiers[slotIndex] = tier;
        renderSlots();
        renderDailyPickPane();
      });
      list.appendChild(row);
    });
    content.appendChild(list);
  }

  async function finishDailyChallenge() {
    const { teamRating, teamElo } = computeTeam();
    const opponent = dailyOpponent();
    const result = simulateMatch(teamElo, opponent.elo);
    const key = todayKey();
    const store = await loadDailyStore();
    let streak = store.streak || 0;
    // The streak tracks consecutive days WON, not just consecutive days
    // played — showing up and losing today's match breaks it exactly like
    // skipping a day would. That's the whole point of simulating a real
    // match here instead of just grading the picks.
    if (store.lastPlayedDate) {
      const diffDays = Math.round((new Date(key) - new Date(store.lastPlayedDate)) / 86400000);
      streak = diffDays === 0 ? streak : (diffDays === 1 && result.won) ? streak + 1 : (result.won ? 1 : 0);
    } else {
      streak = result.won ? 1 : 0;
    }
    store.streak = streak;
    store.lastPlayedDate = key;
    store.history = store.history || {};
    // The squad itself is the actual payoff — persisted here (not just the
    // score) so the result screen can show who you drafted, both right now
    // and if you come back to today's already-completed result later after
    // slots has been overwritten by something else (Explore, a fresh draft).
    const entry = {
      score: teamRating,
      tiers: dailyPickTiers.slice(),
      squad: slots.map((s) => ({ key: s.key, name: s.player?.name, nation: s.player?.nation })),
      opponent: { nation: opponent.nation, elo: opponent.elo },
      result: { myScore: result.myScore, oppScore: result.oppScore, won: result.won },
    };
    store.history[key] = entry;
    store.bestScore = Math.max(store.bestScore || 0, teamRating);
    await saveDailyStore(store, key, entry);
    await renderDailyResultScreen(entry);
    showScreen("dailyResult");
  }

  const TIER_SQUARES = ["🟩", "🟨", "🟧", "🟥"];

  async function dailyShareText(entry) {
    const grid = entry.tiers.map((t) => TIER_SQUARES[t] ?? "⬜").join("");
    const store = await loadDailyStore();
    const matchLine = entry.result
      ? `${entry.result.won ? "✅ Beat" : "❌ Lost to"} ${entry.opponent.nation} ${entry.result.myScore}-${entry.result.oppScore}\n`
      : "";
    return `Undefeated XV — Daily #${dailyDayNumber()}\nRating: ${entry.score}\n${grid}\n${matchLine}🔥 ${store.streak || 0} day win streak`;
  }

  async function renderDailyResultScreen(entry) {
    const store = await loadDailyStore();
    $("daily-result-title").textContent = `Daily #${dailyDayNumber()}`;
    // Restore slots from the SAVED squad, not whatever slots currently holds
    // — re-visiting today's already-completed result after doing something
    // else (Explore, a fresh free-play draft) must still show the real XV
    // that earned this score, not stale/unrelated state.
    if (entry.squad) {
      const playersByKey = new Map(PLAYERS.map((p) => [`${p.name}|${p.nation}`, p]));
      slots = FORMATION.map((f) => {
        const saved = entry.squad.find((s) => s.key === f.key);
        const player = saved ? playersByKey.get(`${saved.name}|${saved.nation}`) : null;
        return { ...f, player: player || null };
      });
    }
    renderSquadInto("daily-result-squad", false);
    $("daily-result-score").textContent = entry.score;

    // Older cached daily entries (from before match simulation existed)
    // won't have result/opponent — guard so revisiting one doesn't break.
    const matchEl = $("daily-result-match");
    if (entry.result && entry.opponent) {
      matchEl.classList.remove("hidden");
      matchEl.classList.toggle("win", entry.result.won);
      matchEl.classList.toggle("loss", !entry.result.won);
      matchEl.innerHTML = `
        <span class="rr-tag">${entry.result.won ? "Win" : "Loss"}</span>
        <span>vs ${flagFor(entry.opponent.nation)} ${entry.opponent.nation}</span>
        <span>${entry.result.myScore}–${entry.result.oppScore}</span>
      `;
    } else {
      matchEl.classList.add("hidden");
    }

    $("daily-result-grid").innerHTML = entry.tiers
      .map((t) => `<span class="tier-square tier-${t}">${TIER_SQUARES[t] ?? "⬜"}</span>`)
      .join("");
    $("daily-result-streak").textContent = `🔥 ${store.streak || 0} day win streak · Best: ${store.bestScore || entry.score}`;
    $("btn-daily-share").onclick = async () => {
      const text = await dailyShareText(entry);
      try {
        await navigator.clipboard.writeText(text);
        $("btn-daily-share").textContent = "Copied ✓";
        setTimeout(() => ($("btn-daily-share").textContent = "📋 Share result"), 1500);
      } catch {
        alert(text);
      }
    };
  }

  // ---------- Reset ----------
  function resetDraft() {
    slots = FORMATION.map((f) => ({ ...f, player: null }));
    currentSpinEra = null;
    dateChangeUsed = false;
    teamChangeUsed = false;
    team = { name: null, savedId: null, elo: TEAM_START_ELO, matches: [] };
    $("spin-controls").classList.remove("hidden");
    $("daily-opponent-banner").classList.add("hidden");
    renderSlots();
    renderPickPane();
  }

  // ---------- Wiring ----------
  function wireEvents() {
    $("btn-account").addEventListener("click", async () => {
      if (currentUser) {
        await window.UndefeatedBackend.signOut();
        return;
      }
      $("signin-form").classList.remove("hidden");
      $("signin-email-input").focus();
    });
    $("btn-signin-cancel").addEventListener("click", () => {
      $("signin-form").classList.add("hidden");
      $("signin-status").textContent = "";
    });
    $("btn-signin-send").addEventListener("click", () => {
      const email = $("signin-email-input").value.trim();
      if (!email) { $("signin-email-input").focus(); return; }
      sendMagicLink(email);
    });
    $("signin-email-input").addEventListener("keydown", (e) => {
      if (e.key !== "Enter") return;
      const email = e.target.value.trim();
      if (email) sendMagicLink(email);
    });
    $("toggle-stats").addEventListener("change", (e) => {
      $("toggle-stats-label").textContent = e.target.checked ? "See the stats" : "No stats";
    });
    $("btn-start").addEventListener("click", () => {
      blindMode = !$("toggle-stats").checked;
      draftMode = "spin";
      resetDraft();
      showScreen("draft");
    });
    $("btn-how").addEventListener("click", () => showScreen("how"));
    $("btn-how-back").addEventListener("click", () => showScreen("home"));
    $("btn-ratings").addEventListener("click", () => {
      showScreen("ratings");
      renderRatingsList("");
    });
    $("btn-ratings-back").addEventListener("click", () => showScreen("home"));
    $("ratings-search").addEventListener("input", (e) => renderRatingsList(e.target.value));
    $("btn-spin-all").addEventListener("click", spinAll);
    $("btn-spin-date").addEventListener("click", spinChangeDate);
    $("btn-spin-team").addEventListener("click", spinChangeTeam);
    $("btn-explore").addEventListener("click", () => {
      // Before any match is played, the team's ladder Elo IS the squad's
      // actual computed strength (same rating-to-Elo conversion computeTeam()
      // already uses elsewhere) — not the flat TEAM_START_ELO placeholder
      // resetDraft() sets before a single player is even picked. Once a
      // match has been played, team.elo is real ladder history and must not
      // be overwritten by re-deriving it from the squad again.
      if (team.matches.length === 0) team.elo = computeTeam().teamElo;
      showScreen("explore");
      renderExploreScreen();
    });
    $("btn-explore-back").addEventListener("click", () => showScreen("draft"));
    $("explore-search").addEventListener("input", renderExploreScreen);
    $("btn-leaderboard").addEventListener("click", () => {
      showScreen("leaderboard");
      renderLeaderboardScreen();
    });
    $("btn-leaderboard-back").addEventListener("click", () => showScreen("explore"));
    $("btn-daily").addEventListener("click", startDailyChallenge);
    $("btn-daily-back").addEventListener("click", () => showScreen("home"));
    $("btn-load-team").addEventListener("click", () => {
      showScreen("savedTeams");
      renderSavedTeamsList();
    });
    $("btn-saved-teams-back").addEventListener("click", () => showScreen("home"));
    $("btn-save-team").addEventListener("click", saveTeam);
    $("btn-save-team-confirm").addEventListener("click", confirmSaveTeamName);
    $("save-team-name-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter") confirmSaveTeamName();
    });
    $("btn-play-another").addEventListener("click", () => {
      $("save-team-form").classList.add("hidden");
      showScreen("explore");
      renderExploreScreen();
    });
    $("btn-restart").addEventListener("click", () => {
      $("save-team-form").classList.add("hidden");
      showScreen("home");
    });
  }

  // ---------- Init ----------
  loadData()
    .then(async () => {
      wireEvents();
      renderSlots();
      showScreen("home");
      await initAuth();
    })
    .catch((err) => {
      document.body.innerHTML = `<p style="color:#c74b3f;padding:20px;">Couldn't load player data: ${err.message}. If you opened this file directly, run a local server (see README) instead of double-clicking index.html.</p>`;
    });
})();
