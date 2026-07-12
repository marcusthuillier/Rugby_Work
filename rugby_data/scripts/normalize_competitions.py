"""
normalize_competitions.py
Competition metadata not already covered by the existing match_meta.csv:
  - rugbypy competition registry (competition_id, competition_name)
  - transientlunatic competition/season coverage (slug, season range, match count)

Produces: rugby_data/processed/competitions.csv
"""
import os
import datetime
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RUGBY_DATA = os.path.join(ROOT, "rugby_data")
PROCESSED = os.path.join(RUGBY_DATA, "processed")
RETRIEVED_AT = datetime.date.today().isoformat()


def main():
    rows = []

    rp_path = os.path.join(RUGBY_DATA, "raw", "rugbypy", "competition_registry.csv")
    if os.path.exists(rp_path):
        rp = pd.read_csv(rp_path)
        for _, r in rp.iterrows():
            rows.append({
                "competition_id": r["competition_id"], "competition_name": r["competition_name"],
                "season_start": "", "season_end": "", "n_matches": "",
                "source": "rugbypy (competition_registry.csv)", "retrieved_at": RETRIEVED_AT,
            })

    tl_path = os.path.join(PROCESSED, "transientlunatic_matches.csv")
    if os.path.exists(tl_path):
        tl = pd.read_csv(tl_path)
        grp = tl.groupby(["competition", "season"]).size().reset_index(name="n_matches")
        for _, r in grp.iterrows():
            season = str(r["season"])
            start, end = (season.split("-") + [""])[:2] if "-" in season else ("", "")
            rows.append({
                "competition_id": "", "competition_name": r["competition"],
                "season_start": start, "season_end": end, "n_matches": r["n_matches"],
                "source": "transientlunatic/Rugby-Data", "retrieved_at": RETRIEVED_AT,
            })

    out_df = pd.DataFrame(rows)
    out_path = os.path.join(PROCESSED, "competitions.csv")
    out_df.to_csv(out_path, index=False)
    print(f"Saved {out_path}: {len(out_df)} rows")


if __name__ == "__main__":
    main()
