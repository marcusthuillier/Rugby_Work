"""
_convert_wikimedia.py
Converts the raw Wikimedia Commons World Rugby rankings JSON (wide format,
one row per week, one column per team = rank position) into:
  - raw/rankings/wikimedia_mens_rankings.csv       (wide, as fetched, per doc spec)
  - processed/rankings_mens_long.csv                (long/tidy: date, team, rank_position)
"""
import json
import os
import datetime
import pandas as pd

HERE = os.path.dirname(__file__)
RAW_JSON = os.path.join(HERE, "wikimedia_mens_rankings_raw.json")
WIDE_OUT = os.path.join(HERE, "wikimedia_mens_rankings.csv")
LONG_OUT = os.path.abspath(os.path.join(HERE, "..", "..", "processed", "rankings_mens_long.csv"))
SOURCE = "Wikimedia Commons Data:Men's_World_Rugby_rankings.tab"
RETRIEVED_AT = datetime.date.today().isoformat()

def main():
    with open(RAW_JSON, encoding="utf-8") as f:
        data = json.load(f)

    fields = [f["name"] for f in data["schema"]["fields"]]
    rows = data["data"]

    wide_df = pd.DataFrame(rows, columns=fields)
    wide_df.to_csv(WIDE_OUT, index=False)
    print(f"Saved wide format: {WIDE_OUT} ({wide_df.shape})")

    team_cols = [c for c in fields if c != "date"]
    long_df = wide_df.melt(id_vars=["date"], value_vars=team_cols,
                            var_name="team_raw", value_name="rank_position")
    long_df["source"] = SOURCE
    long_df["retrieved_at"] = RETRIEVED_AT
    long_df = long_df.dropna(subset=["rank_position"])
    long_df.to_csv(LONG_OUT, index=False)
    print(f"Saved long format: {LONG_OUT} ({long_df.shape})")

if __name__ == "__main__":
    main()
