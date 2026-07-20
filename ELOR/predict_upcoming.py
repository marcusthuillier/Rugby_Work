"""
predict_upcoming.py
Predicts upcoming (not-yet-played) matches using the current ratings from
all three rating views built in this project: single Elo, the Attack/Defense
split, and the empirically-best combination of the two (a plain 50/50
average -- see combined_rating_test.py for why a "smarter" fitted blend
actually does WORSE under cross-validation and isn't used here).

Pulls upcoming fixtures directly from the World Rugby API (status="U"),
reusing fetch_results.py's own sport/competition filters (men's XV senior
internationals only) so scope stays consistent with the rest of this
project -- this is a read-only query, it never touches fixtures.csv.

Matches where either team has no current rating (a team fixtures.csv has
never seen, e.g. a provincial/development side) are logged and skipped, not
guessed.

Run from the ELOR/ directory: python predict_upcoming.py [--days N]
"""
import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import requests
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fetch_results import BASE_URL, should_exclude  # reuse the proven filter

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "data", "output")

HOME_ADV_ELO = 125  # recalibrated 2026-07-19, see functions.py


# Teams whose name isn't a country -- needed to check the match venue's
# country against the *actual* home team's country, not just trust that
# teams[0] always means "playing at home". Found this was necessary by
# checking the API's own `venue` field directly: "Fiji vs Canada" showed up
# scheduled at Hanazono Rugby Stadium, JAPAN (Pacific Nations Cup uses
# centralized neutral venues) -- Fiji was being credited with a home-
# advantage boost it doesn't get in that match. Not an exhaustive list --
# covers what's shown up in practice (NZ provincial rugby, the main gap
# found) -- anything not listed here falls back to comparing the team's own
# name against the venue country directly, which is correct for actual
# national teams.
TEAM_COUNTRY_ALIASES = {
    "Northland": "New Zealand", "Auckland": "New Zealand", "Waikato": "New Zealand",
    "Counties Manukau": "New Zealand", "Bay of Plenty": "New Zealand",
    "Taranaki": "New Zealand", "Manawatu": "New Zealand", "Wellington": "New Zealand",
    "Tasman": "New Zealand", "Canterbury": "New Zealand", "Otago": "New Zealand",
    "Southland": "New Zealand", "North Harbour": "New Zealand", "Hawke's Bay": "New Zealand",
}


def fetch_upcoming(days_ahead: int) -> list[dict]:
    today = datetime.today().strftime("%Y-%m-%d")
    end = (datetime.today() + timedelta(days=days_ahead)).strftime("%Y-%m-%d")
    matches = []
    page = 1
    while True:
        params = {
            "language": "en", "pageSize": 100, "page": page, "sort": "asc",
            "statuses": "U", "startDate": today, "endDate": end,
        }
        r = requests.get(BASE_URL, params=params, timeout=30)
        r.raise_for_status()
        data = r.json()
        content = data.get("content", [])
        if not content:
            break
        for m in content:
            if should_exclude(m):
                continue
            teams = m.get("teams", [])
            if len(teams) < 2:
                continue
            date_label = m.get("time", {}).get("label", "")
            home_team = teams[0]["name"]
            away_team = teams[1]["name"]
            venue = m.get("venue") or {}
            venue_country = venue.get("country")
            home_country = TEAM_COUNTRY_ALIASES.get(home_team, home_team)
            # Only apply home advantage if the match is actually being played
            # in the listed home team's own country. Missing venue data
            # defaults to trusting teams[0] (prior behavior), since that's
            # still correct in the common case -- this only downgrades to
            # neutral when we have positive evidence the venue is elsewhere.
            is_neutral = venue_country is not None and venue_country != home_country
            matches.append({
                "date": date_label,
                "competition": m.get("competition", ""),
                "home_team": home_team,
                "away_team": away_team,
                "venue": venue.get("name"),
                "venue_country": venue_country,
                "neutral": is_neutral,
            })
        if page >= data.get("pageInfo", {}).get("numPages", 1):
            break
        page += 1
    return matches


def predict_one(row, rank_lookup, ad_lookup, ad_meta):
    home, away = row["home_team"], row["away_team"]
    if home not in rank_lookup or away not in rank_lookup:
        return None
    if home not in ad_lookup or away not in ad_lookup:
        return None

    # Zero out both models' home-advantage terms when the venue check found
    # this isn't actually the home team's own country (e.g. Pacific Nations
    # Cup matches hosted in Japan) -- neither side gets a boost at a truly
    # neutral venue.
    is_neutral = row.get("neutral", False)
    home_adv_elo = 0 if is_neutral else HOME_ADV_ELO

    home_elo, away_elo = rank_lookup[home], rank_lookup[away]
    p_elo = 1.0 / (1 + 10 ** ((away_elo - (home_elo + home_adv_elo)) / 400))

    home_att, home_def = ad_lookup[home]
    away_att, away_def = ad_lookup[away]
    baseline = ad_meta["baseline_score"]
    home_adv_ad = 0 if is_neutral else ad_meta["home_advantage_points"]
    exp_home_score = baseline * 10 ** ((home_att + home_adv_ad - away_def) / 400)
    exp_away_score = baseline * 10 ** ((away_att - home_def) / 400)
    net_diff = (home_att + home_adv_ad - away_def) - (away_att - home_def)
    logit = ad_meta["calibration_intercept"] + ad_meta["calibration_coef"] * net_diff
    p_ad = 1.0 / (1 + np.exp(-logit))

    p_combined = (p_elo + p_ad) / 2  # empirically the best method, see combined_rating_test.py

    return {
        "date": row["date"], "competition": row["competition"],
        "home_team": home, "away_team": away,
        "venue": row.get("venue"), "neutral_venue": is_neutral,
        "home_elo": round(home_elo), "away_elo": round(away_elo),
        "p_home_elo": round(p_elo, 3), "p_home_attack_defense": round(p_ad, 3),
        "p_home_combined": round(p_combined, 3),
        "predicted_home_score": round(exp_home_score, 1),
        "predicted_away_score": round(exp_away_score, 1),
        "predicted_margin": round(exp_home_score - exp_away_score, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=60, help="How many days ahead to look")
    args = parser.parse_args()

    print(f"Fetching upcoming fixtures from the World Rugby API (next {args.days} days)...")
    upcoming = fetch_upcoming(args.days)
    print(f"{len(upcoming)} upcoming men's XV senior matches found")

    rank = pd.read_csv(os.path.join(OUT_DIR, "get_rank.csv"))
    rank_lookup = dict(zip(rank["Team"], rank["ELO"]))
    ad = pd.read_csv(os.path.join(OUT_DIR, "attack_defense_ratings.csv"))
    ad_lookup = {row["Team"]: (row["Attack"], row["Defense"]) for _, row in ad.iterrows()}
    with open(os.path.join(OUT_DIR, "attack_defense_meta.json"), encoding="utf-8") as f:
        ad_meta = json.load(f)

    predictions, skipped = [], []
    for row in upcoming:
        pred = predict_one(row, rank_lookup, ad_lookup, ad_meta)
        if pred is None:
            skipped.append(row)
        else:
            predictions.append(pred)

    print(f"{len(predictions)} predicted, {len(skipped)} skipped (no current rating for one or both teams)")

    df = pd.DataFrame(predictions).sort_values("date")
    out_path = os.path.join(OUT_DIR, "upcoming_predictions.csv")
    df.to_csv(out_path, index=False)
    print(f"Saved -> {out_path}")

    if skipped:
        skipped_path = os.path.join(OUT_DIR, "upcoming_predictions_skipped.csv")
        pd.DataFrame(skipped).to_csv(skipped_path, index=False)
        print(f"Skipped matches (no rating available) -> {skipped_path}")

    if len(df):
        print(f"\nNext {min(15, len(df))} predicted matches:")
        show = df.head(15).copy()
        show["pick"] = np.where(show["p_home_combined"] >= 0.5, show["home_team"], show["away_team"])
        show["pick_prob"] = np.where(show["p_home_combined"] >= 0.5, show["p_home_combined"],
                                      1 - show["p_home_combined"])
        for _, r in show.iterrows():
            print(f"  {r['date']}  {r['home_team']:20s} vs {r['away_team']:20s}  "
                  f"predicted {r['predicted_home_score']:.0f}-{r['predicted_away_score']:.0f}  "
                  f"({r['pick']} {r['pick_prob']*100:.0f}%)")


if __name__ == "__main__":
    main()
