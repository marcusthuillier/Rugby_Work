"""
compare_models.py
Compares the two player-impact models (SPM's avg_impact rate stat vs RAPM's
points-swing coefficient) for players both models could rate. They measure
different things (box-score production vs lineup-outcome correlation), so
this isn't a "which is right" check -- it's a sanity check on whether they
broadly agree, and a look at where they diverge and why that might be.

Run from this directory: python compare_models.py (requires build_player_ratings.py
and fit_rapm.py to have been run first)
"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "data", "output")

MIN_MATCHES = 10


def main():
    spm = pd.read_csv(os.path.join(OUT_DIR, "player_leaderboard.csv"))
    rapm = pd.read_csv(os.path.join(OUT_DIR, "player_rapm.csv"))

    merged = spm.merge(rapm, on="player_name", suffixes=("_spm", "_rapm"))
    merged = merged[merged["matches_played"] >= MIN_MATCHES]
    print(f"{len(merged)} players with >= {MIN_MATCHES} matches rated by both models")

    corr = merged["avg_impact"].corr(merged["rapm"])
    print(f"\nCorrelation between SPM avg_impact and RAPM: {corr:.3f}")
    print("(Positive-but-modest is the expected result -- they use disjoint "
          "information: SPM only sees the tracked box-score stats, RAPM only "
          "sees lineup co-occurrence. Strong agreement on the very best "
          "players, useful disagreement elsewhere.)")

    for col in ["avg_impact", "rapm"]:
        merged[f"{col}_rank"] = merged[col].rank(ascending=False)
    merged["rank_gap"] = (merged["avg_impact_rank"] - merged["rapm_rank"]).abs()

    out_path = os.path.join(OUT_DIR, "spm_vs_rapm_comparison.csv")
    merged.sort_values("avg_impact", ascending=False).to_csv(out_path, index=False)
    print(f"\nSaved full comparison -> {out_path}")

    print("\nTop 10 by SPM rate, with their RAPM rank alongside:")
    print(merged.sort_values("avg_impact", ascending=False).head(10)
          [["player_name", "matches_played", "avg_impact", "avg_impact_rank", "rapm", "rapm_rank"]]
          .to_string(index=False))

    print("\nBiggest rank disagreements (rated highly by one model, not the other) "
          "-- players worth a closer look, either real (a player whose value isn't "
          "in the 13 tracked stats) or a data quirk (name variants splitting one "
          "player's appearances across two rows):")
    print(merged.sort_values("rank_gap", ascending=False).head(15)
          [["player_name", "matches_played", "avg_impact_rank", "rapm_rank", "rank_gap"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
