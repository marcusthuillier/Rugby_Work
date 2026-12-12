"""Charts for the Player Impact Model article, from data/output (v1) and v2/output (v2)."""
import os
import sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import series_charts as sc

OUT = os.path.join(HERE, "..", "Articles", "images")
os.makedirs(OUT, exist_ok=True)

# 1. v1 learned the scoring rules: fitted points-per-unit vs the real value.
w1 = pd.read_csv(os.path.join(HERE, "data", "output", "spm_stat_weights.csv")).set_index("stat_name")["points_value"]
fig, ax = sc.new((8.5, 4.4))
rows = [("A try", w1["tries"], 5.0), ("A goal-kicked point", w1["kicking_points"], 1.0)]
for y, (lab, fit, true) in enumerate(reversed(rows)):
    b = ax.barh([y], [fit], color=sc.SERIES[0], height=0.5)
    sc.round_bars(ax, b, radius=0.05)
    ax.plot([true, true], [y - 0.32, y + 0.32], color=sc.TEXT, linewidth=2)
    ax.text(fit + 0.12, y + 0.12, f"model: {fit:.2f}", color=sc.TEXT, fontsize=10.5, va="center", fontweight="bold")
    ax.text(fit + 0.12, y - 0.16, f"rulebook: {true:.0f}", color=sc.TEXT_2, fontsize=10, va="center")
ax.set_yticks([0, 1])
ax.set_yticklabels([r[0] for r in reversed(rows)])
ax.set_xlim(0, 6.6)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Points of match margin per unit, learned by the model (black tick = real value)")
ax.set_title("The model rediscovered the scoring rules. That was the problem.", pad=24)
sc.subtitle(ax, "Version 1 · ridge regression on 1,769 matches · nobody told it what a try is worth")
sc.source(fig, "Source: RugbyPass per-player match stats · 8 competitions · 2016-2026")
sc.save(fig, os.path.join(OUT, "v1_scoring_rules.png"))

# 2. v2 weights: what moves the margin once scoring stats are gone.
w2 = pd.read_csv(os.path.join(HERE, "v2", "output", "stat_weights.csv"), index_col=0)["points_per_unit"]
LAB = {"CleanBreaks": "Clean breaks", "TurnoverWon": "Turnovers won", "KickPossessionRetained": "Kicks regathered",
       "KickInTouch": "Kicks to touch", "LineoutsWon": "Lineouts won", "RedCards": "Red cards",
       "TurnoverBadPass": "Turnovers from bad passes", "KicksFromHand": "Kicks from hand (volume)",
       "YellowCards": "Yellow cards", "TackleTurnover": "Turnovers in the tackle", "Tackles": "Tackles made",
       "Passes": "Passes", "Carries": "Carries", "MissedTackles": "Missed tackles"}
top = w2.sort_values(ascending=False).head(5)
bot = w2.sort_values().head(5)
mid = w2[["Tackles", "Passes", "Carries", "MissedTackles"]]
sel = pd.concat([top, mid.sort_values(ascending=False), bot.sort_values(ascending=False)])
fig, ax = sc.new((9, 6.2))
ys = list(range(len(sel)))[::-1]
for y, (k, v) in zip(ys, sel.items()):
    is_mid = k in mid.index
    col = sc.NEUTRAL if is_mid else (sc.SERIES[0] if v > 0 else sc.SERIES[1])
    b = ax.barh([y], [v], color=col, height=0.62)
    sc.round_bars(ax, b, radius=0.03)
    ax.text(v + (0.03 if v >= 0 else -0.03), y, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right",
            color=sc.TEXT, fontsize=9.5)
ax.axvline(0, color=sc.TEXT_2, linewidth=1)
ax.set_yticks(ys)
ax.set_yticklabels([LAB.get(k, k) for k in sel.index])
ax.set_xlim(-1.25, 1.15)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Points of match margin per unit (net, team vs opponent)")
ax.set_title("With the scoreboard removed, volume stops meaning value", pad=24)
sc.subtitle(ax, "Version 2 · gray = the stats everyone counts, which barely move the margin")
sc.source(fig, "Source: World Rugby (Opta) match feed · 2,447 matches, mostly 2025-2026 · no tries, goals or points used")
sc.save(fig, os.path.join(OUT, "v2_stat_weights.png"))

# ---------------------------------------------------------------- follow-up: opponent + league adjustment
ADJ = os.path.join(HERE, "v2", "output")
import json
meta = json.load(open(os.path.join(ADJ, "opponent_adjust_meta.json")))

# 3. League strength, from players who appear in more than one competition.
ce = pd.read_csv(os.path.join(ADJ, "competition_effects.csv"), index_col=0)
NAME = {"Bunnings Warehouse NPC": "NPC (New Zealand)", "English Premiership": "Premiership", "EPCR Challenge Cup": "Challenge Cup",
        "EPCR Champions Cup": "Champions Cup", "Tests": "Test rugby (reference)", "Japan League One": "Japan League One",
        "Currie Cup": "Currie Cup (South Africa)"}
ce = ce.sort_values("effect_per80")
fig, ax = sc.new((9, 5.6))
for y, (k, r) in enumerate(ce.iterrows()):
    ref = k == "Tests"
    sig = r.ci_low > 0 or r.ci_high < 0
    col = sc.TEXT if ref else (sc.SERIES[1] if r.effect_per80 > 0 and sig else sc.SERIES[0] if sig else sc.NEUTRAL)
    ax.plot([r.ci_low, r.ci_high], [y, y], color=col, linewidth=2, solid_capstyle="round")
    ax.plot([r.effect_per80], [y], "o", color=col, markersize=8, markeredgecolor=sc.SURFACE, markeredgewidth=2)
    if not ref:
        ax.text(r.ci_high + 0.03, y, f"{r.effect_per80:+.2f}", va="center", color=sc.TEXT, fontsize=9.5)
ax.axvline(0, color=sc.TEXT_2, linewidth=1)
ax.set_yticks(range(len(ce)))
ax.set_yticklabels([NAME.get(k, k) for k in ce.index])
ax.grid(axis="y", visible=False)
ax.set_xlim(-0.35, 0.9)
ax.set_xlabel("Extra points per 80 the same player produces vs Test rugby (95% CI)")
ax.set_title("Pro D2 is easier. Not as much easier as I thought.", pad=24)
sc.subtitle(ax, f"Estimated from {meta['n_movers']:,} players who played in two or more competitions · orange = easier than Tests")
sc.source(fig, "Source: World Rugby (Opta) match feed · ELOR opponent ratings · player-cluster bootstrap, 200 resamples")
sc.save(fig, os.path.join(OUT, "v2_league_strength.png"))

# 4. The shrinkage test: top ratings on odd matches vs what the same players did on even matches.
sv = meta["shrinkage_validation"]
vals = [("Rating from odd-numbered matches", sv["top_mean_odd"], sc.NEUTRAL),
        ("Same rating, shrunk for sample size", sv["top_mean_odd_shrunk"], sc.SERIES[0]),
        ("What they did in even-numbered matches", sv["top_mean_even"], sc.TEXT)]
fig, ax = sc.new((8.8, 3.9))
for y, (lab, v, col) in enumerate(reversed(vals)):
    b = ax.barh([y], [v], color=col, height=0.55)
    sc.round_bars(ax, b, radius=0.04)
    ax.text(v + 0.04, y, f"+{v:.2f}", va="center", color=sc.TEXT, fontsize=10.5, fontweight="bold")
ax.set_yticks(range(3))
ax.set_yticklabels([v[0] for v in reversed(vals)])
ax.set_xlim(0, 2.6)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Points per 80 above position average")
ax.set_title("Nearly half of a top rating was luck", pad=24)
sc.subtitle(ax, f"The top 20 at every position ({sv['top_n']} players), rated on half their matches, checked on the other half")
sc.source(fig, "Source: World Rugby (Opta) match feed · opponent- and league-adjusted ratings")
sc.save(fig, os.path.join(OUT, "v2_shrinkage_test.png"))

# 5. Scrum-halves: raw rating vs final rating.
r = pd.read_csv(os.path.join(ADJ, "player_ratings_v2_adjusted.csv"))
sh = r[r.position == "Scrum half"].sort_values("over_per80", ascending=False).head(6).iloc[::-1]
fig, ax = sc.new((9, 4.8))
for y, x in enumerate(sh.itertuples()):
    ax.plot([x.final_per80, x.over_per80], [y, y], color=sc.NEUTRAL, linewidth=2.5, solid_capstyle="round", zorder=1)
    ax.plot([x.over_per80], [y], "o", color=sc.NEUTRAL, markersize=9, zorder=2)
    ax.plot([x.final_per80], [y], "o", color=sc.SERIES[0], markersize=9, markeredgecolor=sc.SURFACE, markeredgewidth=2, zorder=3)
    ax.text(max(x.over_per80, x.final_per80) + 0.08, y, f"{x.minutes:,.0f} min · #{x.rank_raw} → #{x.rank_final}",
            va="center", color=sc.TEXT_2, fontsize=9)
ax.set_yticks(range(len(sh)))
ax.set_yticklabels([f"{x.player} ({x.team})" for x in sh.itertuples()])
ax.set_xlim(1.0, 5.0)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Points per 80 above an average scrum-half · gray = original, blue = adjusted and shrunk")
ax.set_title("Dupont moves from fifth to second", pad=24)
sc.subtitle(ax, "The original top six scrum-halves, before and after the opponent, league and sample-size corrections")
sc.source(fig, "Source: World Rugby (Opta) match feed, mostly 2025-2026 · kicking value excluded, as in the original")
sc.save(fig, os.path.join(OUT, "v2_scrum_half.png"))
