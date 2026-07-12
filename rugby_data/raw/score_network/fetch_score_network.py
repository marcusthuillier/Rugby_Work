"""
fetch_score_network.py
Pulls the SCORE Network URC player profiles page + its underlying CSV.

Source page: https://data.scorenetwork.org/rugby/URC_players_profiles.html
  - A Quarto-rendered static page (SCORE Sports Data Repository, author
    Phoebe Jones, published 2025-06-26). No data table is rendered into the
    HTML itself -- the page links directly to a plain CSV:
    https://data.scorenetwork.org/data/rugby_player_profiles_2024-25.csv
  - robots.txt (data.scorenetwork.org/robots.txt) has no Disallow rules at
    all, only a Sitemap directive -- unrestricted.
  - 723 players, 7 columns (Name, Position, Age, Birthdate, Height, Weight,
    Team), all 16 URC clubs, 2024-25 season -- matches prior research
    exactly.

Saves the raw HTML page and the raw CSV as-is to raw/score_network/.
"""
import os
import time
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; RugbyDataResearch/1.0; +research use)"}

PAGE_URL = "https://data.scorenetwork.org/rugby/URC_players_profiles.html"
CSV_URL = "https://data.scorenetwork.org/data/rugby_player_profiles_2024-25.csv"


def main():
    r = requests.get(PAGE_URL, headers=HEADERS, timeout=30)
    r.raise_for_status()
    with open(os.path.join(HERE, "URC_players_profiles.html"), "w", encoding="utf-8") as f:
        f.write(r.text)
    print(f"Saved page HTML: {len(r.text)} chars")

    time.sleep(1.5)

    r2 = requests.get(CSV_URL, headers=HEADERS, timeout=30)
    r2.raise_for_status()
    with open(os.path.join(HERE, "rugby_player_profiles_2024-25.csv"), "wb") as f:
        f.write(r2.content)
    print(f"Saved CSV: {len(r2.content)} bytes")


if __name__ == "__main__":
    main()
