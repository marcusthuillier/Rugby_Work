"""
predict.py
Predict the outcome of an upcoming match using the live, retrainable XGBoost
model from model.py (data/output/model_xgb.json + calibrator_xgb.pkl) -- this
replaced the old frozen archive/superseded_model/ weights (2026-07-25 rebuild).
Re-run model.py after refreshing features.csv to keep this current.

Optionally applies a lineup/injury adjustment (--missing-home / --missing-away)
using Player Impact Model's position-adjusted player ratings -- see
lineup_strength.py for how the adjustment is calibrated and its honesty
caveats (n=104 international matches; treat the shift as directional, not
precise).

Usage:
    python predict.py --home "New Zealand" --away "South Africa"
    python predict.py --home "Ireland" --away "England" --neutral
    python predict.py --home "France" --away "Argentina" --competition "Rugby World Cup"
    python predict.py --home "France" --away "Ireland" \\
        --missing-home "Antoine Dupont,Gregory Alldritt" --missing-away "Caelan Doris"
"""

import argparse
import os
import pickle
import math
from datetime import datetime
import numpy as np
import pandas as pd
import xgboost as xgb

FEATURES_PATH  = os.path.join("data", "output", "features.csv")
MODEL_PATH     = os.path.join("data", "output", "model_xgb.json")
CALIBRATOR_PATH = os.path.join("data", "output", "calibrator_xgb.pkl")
RATINGS_PATH   = os.path.join("..", "Player Impact Model", "data", "output",
                               "player_position_adjusted_rating.csv")

# Fitted on lineup_strength.py's 104-match sample (elo_diff + lineup_edge
# joint logistic regression, full-sample fit -- see that script's output).
# Small sample: treat this as a rough, directional screening estimate, not a
# precise calibration. lineup_edge is in "mean position-adjusted z-score per
# squad member" units; SQUAD_SIZE converts a single missing player's rating
# into that unit (removing one player from a 23-man squad and replacing them
# with a hypothetical replacement-level (z=0) player shifts the mean by
# -rating/23).
LINEUP_COEF = 0.4191
SQUAD_SIZE = 23

FEATURE_COLS = [
    "elo_diff",
    "home_prob_elo",
    "home_form_5",
    "home_form_10",
    "away_form_5",
    "away_form_10",
    "home_elo_momentum",
    "away_elo_momentum",
    "h2h_home_winrate",
    "h2h_n_games",
    "rankings_weight",
    "home_experience",
    "away_experience",
    "home_rest_days",
    "away_rest_days",
    "home_margin_form_5",
    "away_margin_form_5",
    "home_home_form_5",
    "away_away_form_5",
]
REST_CAP = 60

HOME_ADVANTAGE = 125  # matches ELOR/functions.py (recalibrated 2026-07-19)

COMPETITION_WEIGHTS = {
    "rugby world cup": 1.0,
    "world cup": 1.0,
    "six nations": 0.9,
    "rugby championship": 0.9,
    "the rugby championship": 0.9,
    "autumn internationals": 0.8,
    "autumn nations series": 0.8,
    "summer series": 0.7,
    "pacific nations cup": 0.7,
    "nations cup": 0.7,
    "test match": 0.6,
    "friendly": 0.3,
    "exhibition": 0.2,
}


def elo_prob(home_elo: float, away_elo: float, neutral: bool = False) -> float:
    ha = 0 if neutral else HOME_ADVANTAGE
    return 1.0 / (1 + math.pow(10, (away_elo - (home_elo + ha)) / 400))


def get_competition_weight(competition: str) -> float:
    comp_lower = competition.lower()
    for key, weight in COMPETITION_WEIGHTS.items():
        if key in comp_lower:
            return weight
    return 0.5  # Default: unknown competition


def lineup_deficit(missing_csv: str, ratings: pd.DataFrame | None) -> tuple[float, list]:
    """Returns (deficit, [(name, rating_z_or_None), ...]) for a comma-separated
    list of missing player names. deficit is the drop in mean per-player
    lineup strength from swapping each named player out for a hypothetical
    replacement-level (z=0) player -- 0.0 if no names given or ratings unavailable."""
    names = [n.strip() for n in missing_csv.split(",") if n.strip()]
    if not names or ratings is None:
        return 0.0, [(n, None) for n in names]
    found = []
    total = 0.0
    for name in names:
        match = ratings[ratings["player_name"] == name]
        rating_z = float(match.iloc[0]["total_rating_z"]) if not match.empty else None
        found.append((name, rating_z))
        if rating_z is not None:
            total += rating_z
    return -total / SQUAD_SIZE, found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--home",        required=True)
    parser.add_argument("--away",        required=True)
    parser.add_argument("--neutral",     action="store_true")
    parser.add_argument("--competition", default="", help="Competition name (optional)")
    parser.add_argument("--missing-home", default="",
                         help="Comma-separated players unavailable for the home team "
                              "(injury/rest/suspension) -- e.g. \"Antoine Dupont,Gregory Alldritt\"")
    parser.add_argument("--missing-away", default="",
                         help="Comma-separated players unavailable for the away team")
    args = parser.parse_args()

    if not os.path.exists(MODEL_PATH) or not os.path.exists(CALIBRATOR_PATH):
        print("Model not found. Run model.py first.")
        return

    if not os.path.exists(FEATURES_PATH):
        print("features.csv not found. Run features.py first.")
        return

    # Load model
    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model(MODEL_PATH)
    with open(CALIBRATOR_PATH, "rb") as f:
        calibrator = pickle.load(f)

    # Load feature history to get team stats
    df = pd.read_csv(FEATURES_PATH, parse_dates=["Date"])
    df = df.sort_values("Date")

    home = args.home
    away = args.away

    def get_team_stats(team: str) -> dict:
        home_games = df[df["Home_Team"] == team].tail(10)
        away_games = df[df["Away_Team"] == team].tail(10)
        all_games = pd.concat([home_games, away_games]).sort_values("Date")

        if all_games.empty:
            return {
                "elo": 1500.0,
                "form_5": 0.5,
                "form_10": 0.5,
                "momentum": 0.0,
                "experience": 0,
                "rest_days": float(REST_CAP),
                "margin_form_5": 0.0,
                "home_venue_form_5": 0.5,
                "away_venue_form_5": 0.5,
            }

        last = all_games.iloc[-1]
        if last["Home_Team"] == team:
            current_elo = float(last["pre_home_elo"])
        else:
            current_elo = float(last["pre_away_elo"])

        # Better: get from get_rank.csv
        rankings_path = os.path.join("..", "ELOR", "data", "output", "get_rank.csv")
        if os.path.exists(rankings_path):
            rankings = pd.read_csv(rankings_path)
            match = rankings[rankings["Team"] == team]
            if not match.empty:
                current_elo = float(match.iloc[0]["ELO"])

        # Form: last N games as home or away
        results = []
        margins = []
        for _, row in all_games.iterrows():
            if row["Home_Team"] == team:
                results.append(float(row["home_win"]))
                margins.append(float(row["Home_Score"]) - float(row["Away_Score"]))
            else:
                results.append(1.0 - float(row["home_win"]) if row["away_win"] else 0.5)
                margins.append(float(row["Away_Score"]) - float(row["Home_Score"]))

        form_5  = float(np.mean(results[-5:]))  if len(results) >= 1 else 0.5
        form_10 = float(np.mean(results[-10:])) if len(results) >= 1 else 0.5
        margin_form_5 = float(np.mean(margins[-5:])) if len(margins) >= 1 else 0.0

        # ELO momentum (approx from pre-game ELOs)
        elo_series = []
        for _, row in all_games.tail(6).iterrows():
            elo_series.append(row["pre_home_elo"] if row["Home_Team"] == team
                              else row["pre_away_elo"])
        momentum = float(elo_series[-1] - elo_series[0]) if len(elo_series) >= 2 else 0.0

        experience = len(df[(df["Home_Team"] == team) | (df["Away_Team"] == team)])

        # Rest days: real days since the team's last recorded game (matches
        # features.py's definition, which uses the next match's date -- here
        # that's "today", since we're predicting an upcoming match).
        rest_days = min((datetime.now() - last["Date"]).days, REST_CAP)
        rest_days = float(max(rest_days, 0))

        # Venue-specific form: win rate in the team's last 5 games AT THIS
        # SIDE specifically (home_home_form_5 if team is home, away_away_form_5
        # if team is away) -- computed by the caller depending on which side
        # `team` ends up on, so both slices are returned here.
        home_only_results = [float(r["home_win"]) for _, r in home_games.iterrows()]
        away_only_results = [1.0 - float(r["home_win"]) if r["away_win"] else 0.5
                              for _, r in away_games.iterrows()]
        home_venue_form_5 = float(np.mean(home_only_results[-5:])) if home_only_results else 0.5
        away_venue_form_5 = float(np.mean(away_only_results[-5:])) if away_only_results else 0.5

        return {
            "elo": current_elo,
            "form_5": form_5,
            "form_10": form_10,
            "momentum": momentum,
            "experience": experience,
            "rest_days": rest_days,
            "margin_form_5": margin_form_5,
            "home_venue_form_5": home_venue_form_5,
            "away_venue_form_5": away_venue_form_5,
        }

    home_stats = get_team_stats(home)
    away_stats = get_team_stats(away)

    # H2H
    h2h_df = df[((df["Home_Team"] == home) & (df["Away_Team"] == away)) |
                ((df["Home_Team"] == away) & (df["Away_Team"] == home))].tail(10)
    h2h_home_wins = 0
    h2h_total = len(h2h_df)
    for _, row in h2h_df.iterrows():
        if row["Home_Team"] == home:
            h2h_home_wins += row["home_win"]
        else:
            h2h_home_wins += row["away_win"]
    h2h_winrate = h2h_home_wins / h2h_total if h2h_total > 0 else 0.5

    home_elo = home_stats["elo"]
    away_elo = away_stats["elo"]
    home_prob_elo = elo_prob(home_elo, away_elo, neutral=args.neutral)
    elo_diff = home_elo - away_elo

    competition_weight = get_competition_weight(args.competition)

    features = np.array([[
        elo_diff,
        home_prob_elo,
        home_stats["form_5"],
        home_stats["form_10"],
        away_stats["form_5"],
        away_stats["form_10"],
        home_stats["momentum"],
        away_stats["momentum"],
        h2h_winrate,
        h2h_total,
        competition_weight,
        home_stats["experience"],
        away_stats["experience"],
        home_stats["rest_days"],
        away_stats["rest_days"],
        home_stats["margin_form_5"],
        away_stats["margin_form_5"],
        home_stats["home_venue_form_5"],
        away_stats["away_venue_form_5"],
    ]])

    prob_home = calibrator.predict_proba(features)[0][1]
    prob_not_home = 1.0 - prob_home

    venue = "neutral venue" if args.neutral else f"{home} home"
    comp_str = f" ({args.competition})" if args.competition else ""

    print()
    print(f"  {home} vs {away}{comp_str}")
    print(f"  Venue: {venue}")
    print(f"  ELO:   {home} {home_elo:.0f}  |  {away} {away_elo:.0f}")
    print()
    print(f"  {'Model: ' + home:<36} {prob_home*100:.1f}%")
    print(f"  {'Model: ' + away:<36} {prob_not_home*100:.1f}%")
    print()
    print(f"  {'ELO baseline: ' + home:<36} {home_prob_elo*100:.1f}%")
    print(f"  {'ELO baseline: ' + away:<36} {(1-home_prob_elo)*100:.1f}%")
    print()
    edge = prob_home - home_prob_elo
    if abs(edge) > 0.03:
        direction = "overestimates" if edge < 0 else "underestimates"
        print(f"  Note: ELO {direction} {home}'s chances by {abs(edge)*100:.1f}pp")
    print()
    print(f"  H2H ({h2h_total} games): {home} win rate {h2h_winrate*100:.0f}%")
    print()

    if args.missing_home or args.missing_away:
        ratings = None
        if os.path.exists(RATINGS_PATH):
            ratings = pd.read_csv(RATINGS_PATH)
        else:
            print(f"  WARNING: {RATINGS_PATH} not found -- lineup adjustment skipped "
                  f"(run the Player Impact Model pipeline first)")

        home_deficit, home_missing = lineup_deficit(args.missing_home, ratings)
        away_deficit, away_missing = lineup_deficit(args.missing_away, ratings)
        lineup_edge = home_deficit - away_deficit

        def print_missing(team_label, missing):
            for name, rating_z in missing:
                if rating_z is None:
                    print(f"    {name}: NOT FOUND in player ratings -- ignored")
                else:
                    print(f"    {name} ({team_label}): position-adjusted rating {rating_z:+.2f}")

        print("  --- Lineup adjustment (Player Impact Model ratings) ---")
        print_missing(home, home_missing)
        print_missing(away, away_missing)

        if lineup_edge != 0.0:
            log_odds = math.log(prob_home / (1 - prob_home))
            adjusted_log_odds = log_odds + LINEUP_COEF * lineup_edge
            adjusted_prob_home = 1.0 / (1.0 + math.exp(-adjusted_log_odds))
            print()
            print(f"  {'Lineup-adjusted: ' + home:<36} {adjusted_prob_home*100:.1f}%  "
                  f"({(adjusted_prob_home - prob_home)*100:+.1f}pp vs. unadjusted model)")
            print(f"  {'Lineup-adjusted: ' + away:<36} {(1-adjusted_prob_home)*100:.1f}%")
            print()
            print("  CAVEAT: this shift is fitted on only 104 international matches "
                  "(lineup_strength.py) -- directional, not a precise calibration. "
                  "Treat it as a nudge, not a replacement for the base model.")
        else:
            print("  No matched missing players with a known rating -- no adjustment applied.")
        print()


if __name__ == "__main__":
    main()
