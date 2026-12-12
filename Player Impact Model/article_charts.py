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
