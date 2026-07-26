"""
sweep_real_odds.py
Two things real_odds_backtest.py's single default (threshold=0.58,
min_edge=0.03) can't tell you: (1) whether a stricter/looser bet-selection
rule finds a profitable subset, and (2) that its own reported "REAL ODDS
ONLY" ROI is quietly a Super Rugby-only number already -- aussportsbetting.com's
historical odds sheet only covers Super Rugby's 20 franchises (verified: of
8,992 backtest games, only 1,206 involve two Super Rugby teams, and 1,170 of
THOSE have real odds -- a 97% match rate within that competition, vs. the
13% headline rate you get by dividing by every competition the backtest
covers, most of which this odds source was never going to have).

This script restricts to that clean Super Rugby / real-odds universe
explicitly (no ELO-implied fallback mixed in) and sweeps the bet-selection
threshold and minimum-edge requirement, reporting ROI and bet count for each
combination so you can see whether ANY selection rule shows a real edge, or
whether -4.17% (the default rule's result) is representative of the whole
space.

Run from this directory: python sweep_real_odds.py (requires
data/output/backtest_with_odds.csv from merge_odds.py)
"""
import os
import pandas as pd
from real_odds_backtest import run_backtest

RESULTS_PATH = os.path.join("data", "output", "backtest_with_odds.csv")
OUT_PATH = os.path.join("data", "output", "real_odds_sweep.csv")

SUPER_RUGBY_TEAMS = {
    "Blues", "Brumbies", "Bulls", "Cheetahs", "Chiefs", "Crusaders", "Fijian Drua",
    "Force", "Highlanders", "Hurricanes", "Jaguares", "Kings", "Lions",
    "Moana Pasifika", "Rebels", "Reds", "Sharks", "Stormers", "Sunwolves", "Waratahs",
}

THRESHOLDS = [0.52, 0.55, 0.58, 0.60, 0.65, 0.70, 0.75]
MIN_EDGES  = [0.00, 0.03, 0.05, 0.08, 0.10, 0.15]
MIN_BETS_FOR_SIGNAL = 20  # below this, ROI is too noisy to read as a signal


def year_stability(bets: pd.DataFrame) -> dict:
    """A combo's AGGREGATE ROI can look good purely because 1-2 volatile years
    (often on tiny per-year samples) carried it. Report the year-by-year split
    so that doesn't get mistaken for a stable edge -- a real edge should show
    up as *mostly positive years*, not one huge year offsetting several
    large losses."""
    if bets.empty:
        return {"n_years": 0, "pct_years_positive": None, "worst_year_roi_pct": None}
    yearly = []
    for year, y in bets.groupby("Year"):
        staked = (y["flat_home_stake"] + y["flat_away_stake"]).sum()
        if staked > 0:
            yearly.append(y["flat_pnl_total"].sum() / staked * 100)
    if not yearly:
        return {"n_years": 0, "pct_years_positive": None, "worst_year_roi_pct": None}
    return {
        "n_years": len(yearly),
        "pct_years_positive": round(sum(1 for r in yearly if r > 0) / len(yearly) * 100, 0),
        "worst_year_roi_pct": round(min(yearly), 1),
    }


def main():
    print(f"Loading {RESULTS_PATH}...")
    df = pd.read_csv(RESULTS_PATH, parse_dates=["Date"])

    sr = df[df["Home_Team"].isin(SUPER_RUGBY_TEAMS) & df["Away_Team"].isin(SUPER_RUGBY_TEAMS)]
    real = sr[sr["Home_Odds"].notna()].copy()
    print(f"Super Rugby games: {len(sr)} | with real odds: {len(real)} "
          f"({len(real)/len(sr)*100:.1f}%) -- this is the only clean real-odds "
          f"universe this odds source supports")

    rows = []
    for threshold in THRESHOLDS:
        for min_edge in MIN_EDGES:
            result = run_backtest(real, threshold, flat_stake=1.0, kelly_cap=0.15, min_edge=min_edge)
            bets = result[result["bet_home"] | result["bet_away"]]
            n_bets = len(bets)
            if n_bets == 0:
                rows.append({"threshold": threshold, "min_edge": min_edge, "n_bets": 0,
                             "flat_roi_pct": None, "kelly_roi_pct": None, "reliable": False})
                continue
            flat_staked = (bets["flat_home_stake"] + bets["flat_away_stake"]).sum()
            flat_pnl = bets["flat_pnl_total"].sum()
            kelly_staked = (bets["kelly_home_stake"] + bets["kelly_away_stake"]).sum()
            kelly_pnl = bets["kelly_pnl_total"].sum()
            stability = year_stability(bets)
            rows.append({
                "threshold": threshold,
                "min_edge": min_edge,
                "n_bets": n_bets,
                "flat_roi_pct": round(flat_pnl / flat_staked * 100, 2) if flat_staked > 0 else None,
                "kelly_roi_pct": round(kelly_pnl / kelly_staked * 100, 2) if kelly_staked > 0 else None,
                "reliable": n_bets >= MIN_BETS_FOR_SIGNAL,
                **stability,
            })

    sweep = pd.DataFrame(rows)
    sweep.to_csv(OUT_PATH, index=False)
    print(f"\nSaved full sweep ({len(sweep)} combinations) -> {OUT_PATH}")

    print(f"\n{'='*75}")
    print(f"ALL COMBINATIONS WITH >= {MIN_BETS_FOR_SIGNAL} BETS, sorted by flat ROI")
    print(f"{'='*75}")
    reliable = sweep[sweep["reliable"]].sort_values("flat_roi_pct", ascending=False)
    print(reliable.to_string(index=False))

    print(f"\n{'='*75}")
    print(f"COMBINATIONS WITH < {MIN_BETS_FOR_SIGNAL} BETS (shown for completeness, NOT a signal)")
    print(f"{'='*75}")
    unreliable = sweep[~sweep["reliable"]]
    print(unreliable.to_string(index=False))

    n_profitable = (reliable["flat_roi_pct"] > 0).sum()
    print(f"\n{n_profitable} of {len(reliable)} reliable (n>={MIN_BETS_FOR_SIGNAL}) combinations show positive flat ROI.")

    # A positive AGGREGATE ROI can be entirely a small-sample-per-year fluke --
    # require it to hold up across most individual years too, not just in total.
    stable = reliable[
        (reliable["flat_roi_pct"] > 0)
        & (reliable["pct_years_positive"] >= 60)
        & (reliable["worst_year_roi_pct"] > -25)
    ]
    print(f"{len(stable)} of those also show positive ROI in >=60% of individual "
          f"years AND no single year worse than -25% (i.e. not carried by 1-2 lucky years):")
    if len(stable) > 0:
        print(stable.to_string(index=False))
    else:
        print("None. Every combination with a positive aggregate ROI is carried by "
              "a small number of volatile years on thin per-year samples (see "
              "worst_year_roi_pct) -- not a stable, real edge. The -4.17% default-"
              "threshold result is representative of this whole space: restricting "
              "to the correct real-odds universe (Super Rugby) and sweeping the "
              "selection rule does not surface a trustworthy profitable strategy.")


if __name__ == "__main__":
    main()
