"""
normalize_teams.py
Team-level stats and ratings, normalized to canonical team names.

Produces:
  - rugby_data/processed/teams_stats_normalized.csv  (per-match team stat events, from rugbypy)
  - rugby_data/processed/teams_elo_ratings.csv        (static Elo snapshot, from dirknbr/rugby-elo)
"""
import os
import re
import sys
import datetime
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from _team_normalizer import build_normalizer, load_canon_teams  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RUGBY_DATA = os.path.join(ROOT, "rugby_data")
PROCESSED = os.path.join(RUGBY_DATA, "processed")
RETRIEVED_AT = datetime.date.today().isoformat()

CANON_TEAMS = load_canon_teams()
NORMALIZE = build_normalizer(CANON_TEAMS)


def map_team(raw):
    canonical, _ = NORMALIZE(raw)
    return canonical if canonical else raw


def iso_from_yyyymmdd(x):
    try:
        return datetime.datetime.strptime(str(int(x)), "%Y%m%d").strftime("%Y-%m-%d")
    except (ValueError, TypeError):
        return ""


def build_team_stats():
    path = os.path.join(RUGBY_DATA, "raw", "rugbypy", "team_stats_all.csv")
    if not os.path.exists(path):
        print("  [skip] rugbypy team_stats_all.csv not found")
        return
    df = pd.read_csv(path)
    stat_cols = [
        "22m_entries", "22m_conversion", "line_breaks", "carries", "kicks",
        "post_contact_metres", "dominant_tackles", "tackles_made", "tackles_missed",
        "turnovers_won", "tackle_turnover", "tackle_offload_allowed",
        "ruck_speed_0_3_pct", "ruck_speed_3_6_pct", "ruck_speed_6_plus_pct",
        "rucks_won", "score",
    ]
    stat_cols = [c for c in stat_cols if c in df.columns]
    df["_date_iso"] = df["game_date"].apply(iso_from_yyyymmdd)
    df["_team_c"] = df["team"].apply(map_team)
    df["_opponent_c"] = df["team_vs"].apply(map_team)

    id_cols = ["team_id", "_team_c", "_opponent_c", "_date_iso", "match_id"]
    melted = df.melt(id_vars=id_cols, value_vars=stat_cols, var_name="stat_name", value_name="stat_value")
    melted = melted.dropna(subset=["stat_value"])
    melted = melted.rename(columns={"_team_c": "team", "_opponent_c": "opponent", "_date_iso": "date"})
    melted["source"] = "rugbypy (team_stats_all.csv)"
    melted["retrieved_at"] = RETRIEVED_AT
    out_path = os.path.join(PROCESSED, "teams_stats_normalized.csv")
    melted.to_csv(out_path, index=False)
    print(f"Saved {out_path}: {len(df)} team-match rows -> {len(melted)} stat events")


ELO_LINE_RE = re.compile(r"^([\d.]+)\s+(.+)$")


def parse_elo_block(lines):
    rows = []
    for line in lines:
        line = line.strip()
        m = ELO_LINE_RE.match(line)
        if m:
            rows.append((float(m.group(1)), m.group(2).strip()))
            continue
        m2 = re.match(r"^\(([\d.]+),\s*'(.+)'\)$", line)
        if m2:
            rows.append((float(m2.group(1)), m2.group(2).strip()))
    return rows


def build_elo_ratings():
    path = os.path.join(RUGBY_DATA, "raw", "rugby-elo", "readme.md")
    if not os.path.exists(path):
        print("  [skip] rugby-elo readme.md not found")
        return
    with open(path, encoding="utf-8") as f:
        text = f.read()

    sections = {"national_team": [], "investec_club": []}
    current = None
    for line in text.splitlines():
        if line.strip().startswith("## Ranking"):
            current = "national_team"
            continue
        if line.strip().startswith("## Investec ranking"):
            current = "investec_club"
            continue
        if line.strip().startswith("Last updated") or line.strip() == "":
            continue
        if current:
            sections[current].append(line)

    rows = []
    for scope, lines in sections.items():
        for rating, name in parse_elo_block(lines):
            canonical = map_team(name) if scope == "national_team" else name
            rows.append({
                "scope": scope, "team_raw": name, "team": canonical,
                "elo_rating": rating, "as_of": "2025-11 (per repo readme)",
                "source": "github/dirknbr/rugby-elo (readme.md)",
                "retrieved_at": RETRIEVED_AT,
            })

    out_df = pd.DataFrame(rows)
    out_path = os.path.join(PROCESSED, "teams_elo_ratings.csv")
    out_df.to_csv(out_path, index=False)
    print(f"Saved {out_path}: {len(out_df)} rating rows ({(out_df['scope']=='national_team').sum()} nations, "
          f"{(out_df['scope']=='investec_club').sum()} Investec clubs)")


def main():
    build_team_stats()
    build_elo_ratings()


if __name__ == "__main__":
    main()
