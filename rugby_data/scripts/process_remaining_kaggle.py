"""
process_remaining_kaggle.py
Handles the Kaggle sources that don't fit the match/player/team normalization
pipelines directly:
  - six-nations-historical-data (multi-sheet Excel) -> one CSV per sheet
  - 6-nations-rugby-files/RugbyStats.csv             -> long-format union performance ratings
  - sample-world-rugby-master                         -> filtered to Rugby Union only (drop league)
"""
import os
import datetime
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RUGBY_DATA = os.path.join(ROOT, "rugby_data")
PROCESSED = os.path.join(RUGBY_DATA, "processed")
RETRIEVED_AT = datetime.date.today().isoformat()


def slugify(s):
    return "".join(c if c.isalnum() else "_" for c in s.strip().lower()).strip("_")


def process_six_nations_historical():
    path = os.path.join(RUGBY_DATA, "raw", "kaggle", "six-nations-historical-data", "Kaggle Six Nations.xlsx")
    if not os.path.exists(path):
        print("  [skip] six-nations-historical-data xlsx not found")
        return
    xl = pd.ExcelFile(path)
    out_dir = os.path.join(PROCESSED, "six_nations_historical")
    os.makedirs(out_dir, exist_ok=True)
    for sheet in xl.sheet_names:
        df = xl.parse(sheet)
        df["source"] = "kaggle/cianmcgovernleahy/six-nations-historical-data"
        df["retrieved_at"] = RETRIEVED_AT
        fname = f"{slugify(sheet)}.csv"
        df.to_csv(os.path.join(out_dir, fname), index=False)
        print(f"  sheet '{sheet}' ({df.shape}) -> six_nations_historical/{fname}")


def process_rugby_stats_rankings():
    path = os.path.join(RUGBY_DATA, "raw", "kaggle", "6-nations-rugby-files", "RugbyStats.csv")
    if not os.path.exists(path):
        print("  [skip] RugbyStats.csv not found")
        return
    df = pd.read_csv(path)
    year_cols = [c for c in df.columns if c not in ("Member Union", "Tier")]
    long_df = df.melt(id_vars=["Member Union", "Tier"], value_vars=year_cols,
                       var_name="year", value_name="performance_rating")
    long_df["Member Union"] = long_df["Member Union"].str.title()
    long_df = long_df.rename(columns={"Member Union": "team"})
    long_df["source"] = "kaggle/danieljorna/6-nations-rugby-files (RugbyStats.csv)"
    long_df["retrieved_at"] = RETRIEVED_AT
    out_path = os.path.join(PROCESSED, "six_nations_union_performance_ratings.csv")
    long_df.to_csv(out_path, index=False)
    print(f"  Saved {out_path}: {len(long_df)} rows")


def process_sample_world_rugby():
    path = os.path.join(RUGBY_DATA, "raw", "kaggle", "sample-world-rugby-master", "Sample_World_Rugby.csv")
    if not os.path.exists(path):
        print("  [skip] Sample_World_Rugby.csv not found")
        return
    df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    n_total = len(df)
    df_union = df[df["Type"] == "Rugby Union"].copy()
    n_dropped = n_total - len(df_union)
    df_union["source"] = "kaggle/oliviersportsdata/sample-world-rugby-master"
    df_union["retrieved_at"] = RETRIEVED_AT
    out_path = os.path.join(PROCESSED, "sample_world_rugby_union_odds.csv")
    df_union.to_csv(out_path, index=False)
    print(f"  Saved {out_path}: {len(df_union)} union rows kept, {n_dropped} league rows dropped")


def main():
    print("six-nations-historical-data:")
    process_six_nations_historical()
    print("RugbyStats.csv (union performance ratings):")
    process_rugby_stats_rankings()
    print("sample-world-rugby-master (union-only filter):")
    process_sample_world_rugby()


if __name__ == "__main__":
    main()
