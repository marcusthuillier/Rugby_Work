"""Shared team-name normalizer against the canonical fixtures.csv team set.
Reused by normalize_matches.py, normalize_players.py, normalize_teams.py so
every processed output maps team names the same way.
"""
import os
import re
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CANON_PATH = os.path.join(ROOT, "ELOR", "data", "input", "fixtures.csv")

MANUAL_ALIASES = {
    "United States": "USA",
    "United States of America": "USA",
    "NewZealand": "New Zealand",
    "SouthAfrica": "South Africa",
    "British&Irish Lions": "British & Irish Lions",
    "British and Irish Lions": "British & Irish Lions",
}


def clean_name(raw):
    if not isinstance(raw, str):
        return raw
    s = raw.strip()
    s = re.sub(r"\s+", " ", s)
    s = s.replace("_", " ")
    return s


def load_canon_teams():
    df = pd.read_csv(CANON_PATH)
    return set(df["Home_Team"].unique()) | set(df["Away_Team"].unique())


def build_normalizer(canon_teams=None):
    if canon_teams is None:
        canon_teams = load_canon_teams()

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
        return None, "unmapped"
    return normalize
