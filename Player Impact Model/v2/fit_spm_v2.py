"""Player Impact Model v2: Statistical Plus-Minus on the World Rugby (Opta) feed.

Same idea as v1 (fit_spm.py): regress each match's margin on the two teams' net stat differences, ridge
regularised, then score each player's own stat line with the learned weights. What v2 changes:

  * ~40 count stats instead of 17 (kicking, rucks, set piece, discipline, carry quality)
  * per-80-minute ratings from real minutes played
  * real positions (shirt numbers), stable World Rugby player ids
  * no scoreboard leakage: tries, conversions, penalty goals, points and try assists are left out, so
    the model credits what produces scores (breaks, metres, turnovers, set piece) rather than the scores

Inputs:  rugby_data/processed/wr_team_match_stats.csv, wr_player_match_stats.csv, wr_lineups.csv
Outputs: v2/output/  stat_weights.csv, model_meta.json, player_ratings_v2.csv, compare_v1.csv

Run: python fit_spm_v2.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROC = ROOT / "rugby_data" / "processed"
OUT = HERE / "output"
V1 = HERE.parent / "data" / "output" / "player_position_adjusted_rating.csv"

# Counting stats only (no ratios / percentages / zone splits / scoreboard restatements)
STATS = [
    # carrying
    "Carries", "CarriesMetres", "CarriesCrossedGainLine", "CarryDominant", "CarryIneffective",
    "CleanBreaks", "DefendersBeaten", "Offload", "Passes",
    # defence
    "Tackles", "MissedTackles", "DominantTackles", "TackleTurnover",
    # breakdown
    "RucksWon", "RucksLost", "TurnoverWon",
    # ball lost
    "TurnoverKnockOn", "TurnoverBadPass", "TurnoverCarriedInTouch", "TurnoverLostInRuckOrMaul",
    "TurnoverKickError",
    # kicking (from hand)
    "KicksFromHand", "KickFromHandMetres", "KickInTouch", "KickPossessionRetained", "KickPossessionLost",
    # (PenaltyKickForTouchMetres left out: it is the opponent's reward for a penalty and soaks up its cost)
    # set piece
    "LineoutsWon", "LineoutsLost", "LineoutWonSteal",   # scrums / maul metres exist only at team level
    # discipline
    "PenaltiesConceded", "TotalFreeKicksConceded", "YellowCards", "RedCards",
]
# Restarts are left out on purpose: the team that restarts is the team that just conceded, so restart counts
# restate the scoreboard (net restarts lost vs margin: r = -0.81).
POS = {1: "Prop", 2: "Hooker", 3: "Prop", 4: "Lock", 5: "Lock", 6: "Back row", 7: "Back row", 8: "Back row",
       9: "Scrum half", 10: "Fly half", 11: "Wing", 12: "Centre", 13: "Centre", 14: "Wing",
       15: "Full back"}
MIN_MINUTES = 400
# Kicking stays in the team model (so the other weights are not biased) but is reported separately for players:
# how much a player kicks is mostly the team's game plan, and the territory a kick wins is a team outcome.
# Folding it in made fly-half ratings ~0.86 correlated with kicks per 80.
KICKING = ["KicksFromHand", "KickFromHandMetres", "KickInTouch", "KickPossessionRetained", "KickPossessionLost",
           "TurnoverKickError"]


def main():
    OUT.mkdir(exist_ok=True)
    team = pd.read_csv(PROC / "wr_team_match_stats.csv", low_memory=False)
    play = pd.read_csv(PROC / "wr_player_match_stats.csv", low_memory=False)
    lin = pd.read_csv(PROC / "wr_lineups.csv", low_memory=False)
    for df in (team, play):     # player feed splits penalties conceded by location; the sum is the total
        df["PenaltiesConceded"] = df.get("PenaltyConcededOwnHalf", 0).fillna(0) + df.get("PenaltyConcededOppHalf", 0).fillna(0)
    stats = [s for s in STATS if s in team.columns and s in play.columns]
    missing = sorted(set(STATS) - set(stats))
    if missing:
        print("not in feed, skipped:", missing)

    # ---- team-level regression: margin_home ~ comp home advantage + sum w * (home - away)
    team[stats] = team[stats].fillna(0)
    home = team[team.is_home == 1].set_index("match_id")
    away = team[team.is_home == 0].set_index("match_id")
    ids = home.index.intersection(away.index)
    home, away = home.loc[ids], away.loc[ids]
    net = (home[stats] - away[stats]).astype(float)
    margin = (home.points_for - home.points_against).astype(float)
    comp = home.competition.str.replace(r"\s*\d{4}(-\d{2,4})?", "", regex=True).str.split(" \\| ").str[0]
    dummies = pd.get_dummies(comp, prefix="comp").astype(float)
    mu, sd = net.mean(), net.std().replace(0, 1)
    X = pd.concat([(net - mu) / sd, dummies], axis=1)
    ok = margin.notna()
    X, y = X[ok], margin[ok]
    model = RidgeCV(alphas=np.logspace(-2, 4, 60), cv=5).fit(X, y)
    cv = cross_val_score(model, X, y, cv=KFold(5, shuffle=True, random_state=42), scoring="r2")
    w = pd.Series(model.coef_[:len(stats)], index=stats) / sd
    w.rename("points_per_unit").sort_values(ascending=False).to_csv(OUT / "stat_weights.csv")
    print(f"{len(y)} matches, alpha {model.alpha_:.3g}, 5-fold CV R2 {cv.mean():.3f} (+/- {cv.std():.3f})")

    # ---- player ratings
    play[stats] = play[stats].fillna(0)
    # drop team-matches whose player rows carry no detail (player carries+tackles far below the team totals)
    k = ["match_id", "team"]
    cov = play.groupby(k)[["Carries", "Tackles"]].sum().join(team.set_index(k)[["Carries", "Tackles"]], rsuffix="_t")
    good = cov[(cov.Carries >= 0.9 * cov.Carries_t) & (cov.Tackles >= 0.9 * cov.Tackles_t)].index
    n0 = play[k].drop_duplicates().shape[0]
    play = play.set_index(k).loc[lambda d: d.index.isin(good)].reset_index()
    print(f"player detail present for {len(good)} of {n0} team-matches")
    play["minutes"] = play.get("MinutesPlayedTotal", pd.Series(0, index=play.index)).fillna(0)
    core = [c for c in stats if c not in KICKING]
    kick = [c for c in stats if c in KICKING]
    play["impact"] = play[core].values @ w[core].values
    play["kick_value"] = play[kick].values @ w[kick].values
    # position played IN EACH MATCH (shirt number; bench shirts map to their usual position), so a player who
    # switches positions (e.g. prop/hooker) is compared with the right baseline every time
    BENCH = {16: "Hooker", 17: "Prop", 18: "Prop", 19: "Lock", 20: "Back row", 21: "Scrum half", 22: "Fly half",
             23: "Wing"}
    play["pos_match"] = play.number.map(lambda n: POS.get(int(n)) if n == n and n <= 15 else BENCH.get(int(n)) if n == n else None)
    play = play[play.pos_match.notna() & (play.minutes > 0)]
    base = play.groupby("pos_match").impact.sum() / play.groupby("pos_match").minutes.sum() * 80
    play["over"] = play.impact - play.pos_match.map(base) * play.minutes / 80     # points above position average
    kbase = play.groupby("pos_match").kick_value.sum() / play.groupby("pos_match").minutes.sum() * 80
    play["kick_over"] = play.kick_value - play.pos_match.map(kbase) * play.minutes / 80
    # per-match table, read by opponent_adjust_v2.py
    play[["match_id", "date", "competition", "team", "opponent", "is_home", "player_id", "player", "pos_match",
          "minutes", "impact", "over", "kick_over"]].to_csv(OUT / "player_match_v2.csv", index=False)
    mins_pos = play.groupby(["player_id", "pos_match"]).minutes.sum().reset_index()
    main_pos = mins_pos.sort_values("minutes").groupby("player_id").pos_match.last()
    agg = play.groupby("player_id").agg(player=("player", "last"), team=("team", "last"),
                                        matches=("match_id", "nunique"), minutes=("minutes", "sum"),
                                        impact=("impact", "sum"), over=("over", "sum"),
                                        kick_over=("kick_over", "sum"))
    agg["position"] = agg.index.map(main_pos)
    agg = agg[agg.minutes >= MIN_MINUTES].copy()
    agg["impact_per80"] = agg.impact / agg.minutes * 80
    agg["over_per80"] = agg.over / agg.minutes * 80          # headline rating: points per 80 above position avg
    agg["kicking_per80"] = agg.kick_over / agg.minutes * 80  # separate: kicking value above position avg
    agg["z_in_position"] = agg.over_per80 / agg.groupby("position").over_per80.transform("std")
    agg = agg.sort_values("over_per80", ascending=False)

    # split-half reliability on the headline rating (odd vs even matches)
    play["half"] = play.groupby("player_id").cumcount() % 2
    halves = play.groupby(["player_id", "half"]).agg(o=("over", "sum"), m=("minutes", "sum"))
    halves = halves[halves.m >= MIN_MINUTES / 2]
    hv = (halves.o / halves.m * 80).unstack().dropna()
    hv = hv[hv.index.isin(agg.index)]
    split_half = float(hv[0].corr(hv[1]))

    cols = ["player", "team", "position", "matches", "minutes", "impact_per80", "over_per80", "kicking_per80", "z_in_position"]
    agg[cols].round(3).to_csv(OUT / "player_ratings_v2.csv")

    # ---- compare with v1 by name (v1 has no ids)
    comp_r = None
    if V1.exists():
        v1 = pd.read_csv(V1)
        name_col = next(c for c in v1.columns if "player" in c.lower())
        zc = next((c for c in v1.columns if "z" in c.lower()), None)
        m = agg.reset_index().merge(v1, left_on="player", right_on=name_col, how="inner", suffixes=("", "_v1"))
        if zc and len(m) > 20:
            zc = zc if zc in m.columns else zc + "_v1"
            comp_r = float(m["z_in_position"].corr(m[zc]))
            m[["player", "position", "z_in_position", zc]].to_csv(OUT / "compare_v1.csv", index=False)
            print(f"v1 vs v2 (players in both, n={len(m)}): r = {comp_r:.2f}")

    meta = dict(n_matches=int(len(y)), n_players_rated=int(len(agg)), stats=stats, alpha=float(model.alpha_),
                cv_r2_mean=float(cv.mean()), cv_r2_std=float(cv.std()), split_half_r=split_half,
                min_minutes=MIN_MINUTES, v1_r=comp_r,
                note="No scoring stats (tries, conversions, goals, points, try assists): no scoreboard leakage.")
    json.dump(meta, open(OUT / "model_meta.json", "w"), indent=2)
    print(f"{len(agg)} players rated (>= {MIN_MINUTES} min); split-half reliability r = {split_half:.2f}")
    print("\nTop stat weights (points per unit):")
    print(w.sort_values(ascending=False).head(8).round(3).to_string())
    print(w.sort_values().head(6).round(3).to_string())
    print("\nTop 3 per position (z within position):")
    for p_, d in agg.groupby("position"):
        print(f"  {p_:11s}", ", ".join(f"{r.player} (+{r.over_per80:.1f})" for r in d.head(3).itertuples()))


if __name__ == "__main__":
    main()
