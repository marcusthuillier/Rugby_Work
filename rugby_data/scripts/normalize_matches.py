"""
normalize_matches.py
Section 3 of the rugby data collection spec.

Loads the canonical match-results dataset (ELOR/data/input/fixtures.csv),
profiles it, builds a team-name mapping table across every new source, and
produces:
  - rugby_data/processed/team_name_map.csv
  - rugby_data/processed/matches_normalized.csv  (== "new_matches.csv": new,
    deduplicated match records conformed to the canonical schema)
  - rugby_data/processed/data_conflicts.csv       (score/date disagreements)

Canonical schema (ELOR/data/input/fixtures.csv): Year,Home_Team,Home_Score,Away_Score,Away_Team,Date
  Date format: M/D/YYYY, no zero-padding (e.g. "7/4/2026").
"""
import os
import re
import datetime
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RUGBY_DATA = os.path.join(ROOT, "rugby_data")
CANON_PATH = os.path.join(ROOT, "ELOR", "data", "input", "fixtures.csv")
PROCESSED = os.path.join(RUGBY_DATA, "processed")
RETRIEVED_AT = datetime.date.today().isoformat()

# ---------------------------------------------------------------------------
# Team name normalization
# ---------------------------------------------------------------------------

# Manually curated aliases discovered while profiling each source against the
# canonical team-name set (see MANIFEST.md for how these were found).
MANUAL_ALIASES = {
    "United States": "USA",
    "United States of America": "USA",
    "NewZealand": "New Zealand",
    "SouthAfrica": "South Africa",
    "British&Irish Lions": "British & Irish Lions",
    "British and Irish Lions": "British & Irish Lions",
}


def clean_name(raw: str) -> str:
    if not isinstance(raw, str):
        return raw
    s = raw.strip()
    s = re.sub(r"\s+", " ", s)
    s = s.replace("_", " ")
    return s


def build_normalizer(canon_teams: set):
    def normalize(raw):
        if not isinstance(raw, str) or not raw.strip():
            return None, "empty"
        cleaned = clean_name(raw)
        if cleaned in canon_teams:
            return cleaned, "exact"
        if cleaned in MANUAL_ALIASES and MANUAL_ALIASES[cleaned] in canon_teams:
            return MANUAL_ALIASES[cleaned], "alias"
        titled = cleaned.title()
        if titled in canon_teams:
            return titled, "titlecase"
        # Common "ALLCAPS with no spaces" club abbreviations are left unmapped
        # rather than guessed (per spec: flag, don't guess).
        return None, "unmapped"
    return normalize


# ---------------------------------------------------------------------------
# Canonical dataset
# ---------------------------------------------------------------------------

def load_canonical():
    df = pd.read_csv(CANON_PATH)
    df["_date_iso"] = pd.to_datetime(df["Date"], format="%m/%d/%Y").dt.strftime("%Y-%m-%d")
    canon_teams = set(df["Home_Team"].unique()) | set(df["Away_Team"].unique())

    key_scores = {}
    for _, row in df.iterrows():
        key = (row["_date_iso"], row["Home_Team"], row["Away_Team"])
        key_scores[key] = (row["Home_Score"], row["Away_Score"])
    return df, canon_teams, key_scores


def scores_differ(a, b) -> bool:
    """Compare two score values numerically (not by string repr) so that
    e.g. 20 vs 20.0 vs "20" are all treated as equal."""
    try:
        return float(a) != float(b)
    except (TypeError, ValueError):
        return str(a) != str(b)


def format_date_like_canon(iso_date: str) -> str:
    """Format an ISO date (YYYY-MM-DD) as M/D/YYYY with no zero-padding,
    matching the canonical fixtures.csv convention."""
    y, m, d = iso_date.split("-")
    return f"{int(m)}/{int(d)}/{y}"


# ---------------------------------------------------------------------------
# Per-source loaders -> a common intermediate frame with columns:
# date_iso, home_raw, away_raw, home_score, away_score, competition, source
# ---------------------------------------------------------------------------

def load_transientlunatic():
    path = os.path.join(PROCESSED, "transientlunatic_matches.csv")
    df = pd.read_csv(path)
    df = df.dropna(subset=["date", "home_team", "away_team", "home_score", "away_score"])
    out = pd.DataFrame({
        "date_iso": df["date"],
        "home_raw": df["home_team"],
        "away_raw": df["away_team"],
        "home_score": df["home_score"],
        "away_score": df["away_score"],
        "competition": df["competition"],
        "source": "transientlunatic/Rugby-Data",
    })
    return out


def load_kaggle_lylebegbie():
    path = os.path.join(RUGBY_DATA, "raw", "kaggle", "international-rugby-union-results-from-18712022", "results.csv")
    df = pd.read_csv(path)
    out = pd.DataFrame({
        "date_iso": df["date"],
        "home_raw": df["home_team"],
        "away_raw": df["away_team"],
        "home_score": df["home_score"],
        "away_score": df["away_score"],
        "competition": df["competition"],
        "source": "kaggle/lylebegbie/international-rugby-union-results-from-18712022",
    })
    return out


def load_kaggle_six_nations():
    path = os.path.join(RUGBY_DATA, "raw", "kaggle", "rugby-6-nations-results-2000-2024", "rugby_six_nations.csv")
    df = pd.read_csv(path)
    out = pd.DataFrame({
        "date_iso": df["Date"],
        "home_raw": df["HomeTeam"],
        "away_raw": df["AwayTeam"],
        "home_score": df["HomeScore"],
        "away_score": df["AwayScore"],
        "competition": "Six Nations",
        "source": "kaggle/simfour/rugby-6-nations-results-2000-2024",
    })
    return out


def load_rugby_elo_matches():
    path = os.path.join(RUGBY_DATA, "raw", "rugby-elo", "match_data_20251102.csv")
    df = pd.read_csv(path)
    date_iso = pd.to_datetime(df["date"], format="%d %b %y").dt.strftime("%Y-%m-%d")
    out = pd.DataFrame({
        "date_iso": date_iso,
        "home_raw": df["hometeam"],
        "away_raw": df["awayteam"],
        "home_score": df["home"],
        "away_score": df["away"],
        "competition": "Internationals (dirknbr/rugby-elo)",
        "source": "github/dirknbr/rugby-elo (match_data_20251102.csv)",
    })
    return out


def load_rugby_elo_investec():
    path = os.path.join(RUGBY_DATA, "raw", "rugby-elo", "investec_20251102.csv")
    df = pd.read_csv(path)
    date_iso = pd.to_datetime(df["Date"], format="%d-%b-%Y").dt.strftime("%Y-%m-%d")
    scores = df["Score"].astype(str).str.split("-", n=1, expand=True)
    out = pd.DataFrame({
        "date_iso": date_iso,
        "home_raw": df["Home"],
        "away_raw": df["Away"],
        "home_score": pd.to_numeric(scores[0], errors="coerce"),
        "away_score": pd.to_numeric(scores[1], errors="coerce"),
        "competition": "Investec Champions Cup",
        "source": "github/dirknbr/rugby-elo (investec_20251102.csv)",
    })
    return out.dropna(subset=["home_score", "away_score"])


def load_rugbypy_team_stats():
    path = os.path.join(RUGBY_DATA, "raw", "rugbypy", "team_stats_all.csv")
    if not os.path.exists(path):
        return pd.DataFrame(columns=["date_iso", "home_raw", "away_raw", "home_score", "away_score", "competition", "source"])
    df = pd.read_csv(path)
    df = df.dropna(subset=["match_id", "game_date", "team", "team_vs", "score", "team_vs_score"])
    df = df.drop_duplicates(subset=["match_id"])  # each match appears once per team's perspective
    date_iso = pd.to_datetime(df["game_date"].astype(str), format="%Y%m%d").dt.strftime("%Y-%m-%d")
    out = pd.DataFrame({
        "date_iso": date_iso,
        # rugbypy team_stats does not label home/away explicitly; "team" is
        # treated as home by convention here. The reverse-key check below
        # still catches a duplicate if this guess is backwards for a given match.
        "home_raw": df["team"],
        "away_raw": df["team_vs"],
        "home_score": df["score"],
        "away_score": df["team_vs_score"],
        "competition": "rugbypy (competition unspecified per-match)",
        "source": "rugbypy (team_stats_all.csv)",
    })
    return out


def _load_epcr_comp(comp_key: str, source_label: str):
    """Shared loader for one EPCR competition slice of processed/epcr_matches.csv
    (see raw/epcr/parse_epcr.py for how that intermediate is built, and
    raw/epcr/fetch_epcr.py for how the site's season-widget JSONP endpoint
    was reverse-engineered). Split into two loaders (one per competition) so
    each gets its own fixed source label for team-map/conflict logging,
    matching the one-loader-per-source-file convention used elsewhere in
    this script."""
    path = os.path.join(PROCESSED, "epcr_matches.csv")
    if not os.path.exists(path):
        return pd.DataFrame(columns=["date_iso", "home_raw", "away_raw", "home_score", "away_score", "competition", "source"])
    df = pd.read_csv(path)
    df = df[df["competition_key"] == comp_key]
    out = pd.DataFrame({
        "date_iso": df["date_iso"],
        "home_raw": df["home_team_raw"],
        "away_raw": df["away_team_raw"],
        "home_score": df["home_score"],
        "away_score": df["away_score"],
        "competition": df["competition_raw"],
        "source": source_label,
    })
    return out


def load_epcr_champions_cup():
    return _load_epcr_comp("champions_cup", "historical-stats.epcrugby.com (champions-cup)")


def load_epcr_challenge_cup():
    return _load_epcr_comp("challenge_cup", "historical-stats.epcrugby.com (challenge-cup)")


SOURCE_LOADERS = [
    load_transientlunatic,
    load_kaggle_lylebegbie,
    load_kaggle_six_nations,
    load_rugby_elo_matches,
    load_rugby_elo_investec,
    load_rugbypy_team_stats,
    load_epcr_champions_cup,
    load_epcr_challenge_cup,
]


def main():
    os.makedirs(PROCESSED, exist_ok=True)
    canon_df, canon_teams, canon_keys = load_canonical()
    print(f"Canonical fixtures.csv: {len(canon_df)} matches, {len(canon_teams)} unique team names, "
          f"date range {canon_df['Date'].iloc[0]} .. {canon_df['Date'].iloc[-1]}")

    normalize = build_normalizer(canon_teams)

    team_map_rows = []
    seen_pairs = set()

    def record_map(raw, source):
        if not isinstance(raw, str) or not raw.strip():
            return None
        canonical, match_type = normalize(raw)
        key = (raw, source)
        if key not in seen_pairs:
            seen_pairs.add(key)
            team_map_rows.append({
                "raw_name": raw,
                "source": source,
                "canonical_name": canonical or "",
                "match_type": match_type,
            })
        return canonical

    all_new_rows = []
    conflict_rows = []
    n_dropped_unmapped = 0
    per_source_stats = {}

    for loader in SOURCE_LOADERS:
        frame = loader()
        source_name = frame["source"].iloc[0] if len(frame) else loader.__name__
        n_total = len(frame)
        n_new = 0
        n_matched = 0
        n_conflict = 0
        n_unmapped = 0

        for _, row in frame.iterrows():
            home_c = record_map(row["home_raw"], source_name)
            away_c = record_map(row["away_raw"], source_name)
            if home_c is None or away_c is None:
                n_unmapped += 1
                continue
            date_iso = row["date_iso"]
            if (not isinstance(date_iso, str) or pd.isna(date_iso)
                    or len(date_iso) != 10 or date_iso[4] != "-" or date_iso[7] != "-"):
                n_unmapped += 1
                continue

            fwd_key = (date_iso, home_c, away_c)
            rev_key = (date_iso, away_c, home_c)

            if fwd_key in canon_keys:
                ch, ca = canon_keys[fwd_key]
                if scores_differ(ch, row["home_score"]) or scores_differ(ca, row["away_score"]):
                    conflict_rows.append({
                        "date": date_iso, "home_team": home_c, "away_team": away_c,
                        "canonical_home_score": ch, "canonical_away_score": ca,
                        "source_home_score": row["home_score"], "source_away_score": row["away_score"],
                        "source": source_name, "conflict_type": "score_mismatch_vs_canonical",
                    })
                    n_conflict += 1
                else:
                    n_matched += 1
            elif rev_key in canon_keys:
                ch, ca = canon_keys[rev_key]  # canon stored away as this source's home
                if scores_differ(ch, row["away_score"]) or scores_differ(ca, row["home_score"]):
                    conflict_rows.append({
                        "date": date_iso, "home_team": away_c, "away_team": home_c,
                        "canonical_home_score": ch, "canonical_away_score": ca,
                        "source_home_score": row["away_score"], "source_away_score": row["home_score"],
                        "source": source_name, "conflict_type": "score_mismatch_vs_canonical_reversed_ha",
                    })
                    n_conflict += 1
                else:
                    n_matched += 1
            else:
                all_new_rows.append({
                    "Year": int(date_iso[:4]),
                    "Home_Team": home_c,
                    "Home_Score": row["home_score"],
                    "Away_Score": row["away_score"],
                    "Away_Team": away_c,
                    "Date": format_date_like_canon(date_iso),
                    "source": source_name,
                    "retrieved_at": RETRIEVED_AT,
                    "_key_fwd": fwd_key,
                    "_key_rev": rev_key,
                })
                n_new += 1

        per_source_stats[source_name] = {
            "total_rows": n_total, "matched_existing": n_matched,
            "new_candidates": n_new, "conflicts_vs_canonical": n_conflict,
            "dropped_unmapped_team": n_unmapped,
        }
        n_dropped_unmapped += n_unmapped

    # Deduplicate new-match candidates across sources (same match reported by
    # more than one new source). First occurrence wins; disagreements logged.
    new_df = pd.DataFrame(all_new_rows)
    final_new_rows = []
    if len(new_df):
        seen_new_keys = {}
        for _, row in new_df.iterrows():
            k = row["_key_fwd"]
            k_rev = row["_key_rev"]
            existing = seen_new_keys.get(k)
            if existing is None:
                existing = seen_new_keys.get(k_rev)
            if existing is None:
                seen_new_keys[k] = row
                final_new_rows.append(row)
            else:
                if (scores_differ(existing["Home_Score"], row["Home_Score"]) or
                        scores_differ(existing["Away_Score"], row["Away_Score"])):
                    conflict_rows.append({
                        "date": row["Date"], "home_team": row["Home_Team"], "away_team": row["Away_Team"],
                        "canonical_home_score": "", "canonical_away_score": "",
                        "source_home_score": row["Home_Score"], "source_away_score": row["Away_Score"],
                        "source": f"{row['source']} vs {existing['source']}",
                        "conflict_type": "score_mismatch_between_new_sources",
                    })

    final_new_df = pd.DataFrame(final_new_rows).drop(columns=["_key_fwd", "_key_rev"], errors="ignore")
    matches_out_path = os.path.join(PROCESSED, "matches_normalized.csv")
    final_new_df.to_csv(matches_out_path, index=False)

    team_map_df = pd.DataFrame(team_map_rows)
    team_map_path = os.path.join(PROCESSED, "team_name_map.csv")
    team_map_df.to_csv(team_map_path, index=False)

    conflicts_df = pd.DataFrame(conflict_rows)
    conflicts_path = os.path.join(PROCESSED, "data_conflicts.csv")
    conflicts_df.to_csv(conflicts_path, index=False)

    print(f"\nSaved {matches_out_path}: {len(final_new_df)} new match candidates (deduplicated)")
    print(f"Saved {team_map_path}: {len(team_map_df)} raw team-name entries "
          f"({(team_map_df['canonical_name'] != '').sum()} mapped, "
          f"{(team_map_df['canonical_name'] == '').sum()} unmapped)")
    print(f"Saved {conflicts_path}: {len(conflicts_df)} conflicts logged")
    print(f"\nDropped rows (unmapped team name or bad date): {n_dropped_unmapped}")
    print("\nPer-source summary:")
    for src, stats in per_source_stats.items():
        print(f"  {src}: {stats}")


if __name__ == "__main__":
    main()
