"""
build_player_ratings.py
Applies the per-stat point values learned by fit_spm.py directly to each
player's own box-score line (no re-fitting) to get a per-match SPM impact
score, then aggregates to a player leaderboard.

  player_match_impact = sum_s(points_value_s * player_stat_s)

Two player-level numbers are reported, since they answer different
questions:
  - total_impact   = sum across all matches played (volume: skill x availability)
  - avg_impact     = total_impact / matches_played (rate: skill only)

Run from this directory: python build_player_ratings.py (requires
fit_spm.py to have been run first)
"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "data", "output")

MIN_MATCHES_FOR_RATE_LEADERBOARD = 10


def main():
    wide = pd.read_csv(os.path.join(OUT_DIR, "player_match_wide.csv"))
    wide = wide[wide["side"].isin(["home", "away"])]
    weights = pd.read_csv(os.path.join(OUT_DIR, "spm_stat_weights.csv")).set_index("stat_name")["points_value"]

    stat_cols = list(weights.index)
    wide["match_impact"] = wide[stat_cols].mul(weights, axis=1).sum(axis=1)

    per_match_path = os.path.join(OUT_DIR, "player_match_impact.csv")
    wide[["game_id", "player_name", "team", "competition", "date", "match_impact"]].to_csv(
        per_match_path, index=False
    )
    print(f"Saved per-match player impact -> {per_match_path}")

    agg = wide.groupby("player_name").agg(
        matches_played=("game_id", "nunique"),
        total_impact=("match_impact", "sum"),
        avg_impact=("match_impact", "mean"),
        teams=("team", lambda s: ", ".join(sorted(set(s)))),
        competitions=("competition", lambda s: ", ".join(sorted(set(s)))),
    ).reset_index()

    leaderboard_path = os.path.join(OUT_DIR, "player_leaderboard.csv")
    agg.sort_values("total_impact", ascending=False).to_csv(leaderboard_path, index=False)
    print(f"Saved full player leaderboard ({len(agg)} players) -> {leaderboard_path}")

    print(f"\nTop 15 by TOTAL impact (volume -- rewards playing a lot, all match counts included):")
    print(agg.sort_values("total_impact", ascending=False).head(15)
          [["player_name", "matches_played", "total_impact", "avg_impact"]].to_string(index=False))

    qualified = agg[agg["matches_played"] >= MIN_MATCHES_FOR_RATE_LEADERBOARD]
    print(f"\nTop 15 by AVG impact per match (rate -- min {MIN_MATCHES_FOR_RATE_LEADERBOARD} matches, "
          f"{len(qualified)} of {len(agg)} players qualify):")
    print(qualified.sort_values("avg_impact", ascending=False).head(15)
          [["player_name", "matches_played", "avg_impact", "total_impact"]].to_string(index=False))


if __name__ == "__main__":
    main()
