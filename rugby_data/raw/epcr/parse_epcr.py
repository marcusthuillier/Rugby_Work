"""
parse_epcr.py
Parses the raw per-season JSON files fetched by fetch_epcr.py (one per
competition/season, each holding a {"content": "<html fragment>"} blob) into
one flat intermediate CSV: processed/epcr_matches.csv.

This mirrors the role of processed/transientlunatic_matches.csv for the
transientlunatic source -- a normalized-but-not-yet-deduped-against-canonical
intermediate that normalize_matches.py's EPCR loader then reads.

Each fixture in the HTML fragment is a `[data-fixture]` element inside a
`[data-fixture-block]` div (the sibling `.fix-results-date p` holds the
day-of-month/month/year for every fixture in that block). Fields pulled
straight off the element's data-* attributes: teamaname/teambname (team
names), status (Res=result, Fix=upcoming fixture, Live=in progress at
scrape time, Can=cancelled), competition, round, pool, venue, fixid/fixguid.
Scores come from the nested `.teamA-score` / `.teamB-score` spans.

Only status == "Res" rows with two parseable integer scores are kept as
match results (Fix/Live/Can rows have no final score and are dropped, with
counts logged).
"""
import os
import re
import json
import glob
import datetime
import pandas as pd
from bs4 import BeautifulSoup

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
RUGBY_DATA = os.path.join(ROOT, "rugby_data")
PROCESSED = os.path.join(RUGBY_DATA, "processed")
RETRIEVED_AT = datetime.date.today().isoformat()

MONTH_MAP = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
    "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
}


def parse_date_block(date_p_text: str):
    """'Fri\n  06\n  Dec\n  2024' -> '2024-12-06'. Returns None if unparseable."""
    parts = date_p_text.split()
    # parts like ['Fri', '06', 'Dec', '2024']
    day = month = year = None
    for p in parts:
        if p in MONTH_MAP:
            month = MONTH_MAP[p]
        elif re.fullmatch(r"\d{4}", p):
            year = int(p)
        elif re.fullmatch(r"\d{1,2}", p) and day is None:
            day = int(p)
    if day is None or month is None or year is None:
        return None
    try:
        return datetime.date(year, month, day).isoformat()
    except ValueError:
        return None


def parse_score(el, cls):
    node = el.select_one(cls)
    if node is None:
        return None
    text = node.get_text(strip=True)
    try:
        return int(text)
    except (ValueError, TypeError):
        return None


def main():
    rows = []
    status_counts = {}
    n_no_date = 0
    n_missing_score = 0

    for path in sorted(glob.glob(os.path.join(HERE, "*", "*.json"))):
        comp_key = os.path.basename(os.path.dirname(path))  # champions_cup / challenge_cup
        season_label = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        soup = BeautifulSoup(data.get("content", ""), "lxml")

        for block in soup.select("[data-fixture-block]"):
            date_p = block.select_one(".fix-results-date p")
            date_iso = parse_date_block(date_p.get_text(" ", strip=True)) if date_p else None

            for fx in block.select("[data-fixture]"):
                status = fx.get("data-status", "")
                status_counts[status] = status_counts.get(status, 0) + 1

                if date_iso is None:
                    n_no_date += 1
                    continue
                if status != "Res":
                    continue

                home_score = parse_score(fx, ".teamA-score")
                away_score = parse_score(fx, ".teamB-score")
                if home_score is None or away_score is None:
                    n_missing_score += 1
                    continue

                rows.append({
                    "date_iso": date_iso,
                    "home_team_raw": fx.get("data-teamaname", "").strip(),
                    "away_team_raw": fx.get("data-teambname", "").strip(),
                    "home_score": home_score,
                    "away_score": away_score,
                    "competition_raw": fx.get("data-competition", ""),
                    "competition_key": comp_key,
                    "season": season_label,
                    "round": fx.get("data-round", ""),
                    "pool": fx.get("data-pool", ""),
                    "venue": fx.get("data-venue", ""),
                    "fixid": fx.get("data-fixid", ""),
                    "fixguid": fx.get("data-fixguid", ""),
                })

    out_df = pd.DataFrame(rows)
    os.makedirs(PROCESSED, exist_ok=True)
    out_path = os.path.join(PROCESSED, "epcr_matches.csv")
    out_df.to_csv(out_path, index=False)

    print(f"Parsed {len(rows)} result rows -> {out_path}")
    print(f"Status counts across all fixtures encountered: {status_counts}")
    print(f"Dropped: {n_no_date} (unparseable date), {n_missing_score} (Res status but missing/unparseable score)")
    if len(out_df):
        print(f"Date range: {out_df['date_iso'].min()} .. {out_df['date_iso'].max()}")
        print(f"By competition_key: {out_df['competition_key'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
