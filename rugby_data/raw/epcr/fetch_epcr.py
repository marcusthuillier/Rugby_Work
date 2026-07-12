"""
fetch_epcr.py
Pulls historical Champions Cup + Challenge Cup fixtures/results from
historical-stats.epcrugby.com.

Site structure (reverse-engineered, no API docs published):
  - The fixtures-and-results page for each competition
    (https://historical-stats.epcrugby.com/champions-cup/matches/fixtures-and-results/
     and .../challenge-cup/matches/fixtures-and-results/) renders a season
    <select name="widget-season"> with one <option value="CompId">SeasonLabel</option>
    per season. Changing it does NOT reload the page -- it fires a JSONP
    request against the underlying widget host (livewidgets.sotic.net) with a
    base64-encoded "&CompId=<id>" params string, and swaps in the returned
    HTML fragment client-side (see wp-content/themes/epcr/assets/js/
    widget-reloader.js on the site, and cdn.soticservers.net's
    jquery.soticwidgets.min.js for the JSONP call itself).
  - We replicate that request directly with `requests`, one per season, for
    each competition's widget id:
        Champions Cup: epcr/5a0afd908c27e0bf197b23c6
        Challenge Cup: epcr/5a2024ce7fbfa124007b2436
  - robots.txt (checked separately, logged in MANIFEST) allows this --
    Disallow is empty for User-agent: * except /wp/wp-admin/, which we never
    touch.

Season option lists were scraped once from the two fixtures-and-results pages
and are hardcoded below (they don't change except to gain a new season each
year) -- see SEASONS_CHAMPIONS / SEASONS_CHALLENGE.

Saves one raw JSON file per (competition, season) to
raw/epcr/champions_cup/<season>.json and raw/epcr/challenge_cup/<season>.json
(the JSONP callback wrapper is stripped; what's saved is the parsed
{"content": "<html>..."} dict as JSON -- i.e. raw HTML preserved inside raw
JSON, per the site's actual response shape).

1.5s delay between requests, single-threaded, one host.
"""
import os
import re
import sys
import time
import json
import base64
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
DELAY = 1.5
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; RugbyDataResearch/1.0; +research use)"}

WIDGET_BASE = "https://livewidgets.sotic.net/epcr/en/{admin_id}"

COMPETITIONS = {
    "champions_cup": {
        "admin_id": "5a0afd908c27e0bf197b23c6",
        "seasons": [
            ("1", "1995-1996"), ("2", "1996-1997"), ("3", "1997-1998"), ("4", "1998-1999"),
            ("5", "1999-2000"), ("6", "2000-2001"), ("7", "2001-2002"), ("8", "2002-2003"),
            ("9", "2003-2004"), ("25", "2004-2005"), ("28", "2005-2006"), ("85", "2006-2007"),
            ("203", "2007-2008"), ("242", "2008-2009"), ("258", "2009-2010"), ("305", "2010-2011"),
            ("364", "2011-2012"), ("371", "2012-2013"), ("374", "2013-2014"), ("379", "2014-2015"),
            ("383", "2015-2016"), ("384", "2016-2017"), ("387", "2017-2018"), ("394", "2018-2019"),
            ("409", "2019-2020"), ("413", "2020-2021"), ("418", "2021-2022"), ("420", "2022-2023"),
            ("422", "2023-2024"), ("424", "2024-2025"),
        ],
    },
    "challenge_cup": {
        "admin_id": "5a2024ce7fbfa124007b2436",
        "seasons": [
            ("10", "1996-1997"), ("11", "1997-1998"), ("12", "1998-1999"), ("13", "1999-2000"),
            ("14", "2000-2001"), ("15", "2001-2002"), ("16", "2002-2003"), ("17", "2003-2004"),
            ("26", "2004-2005"), ("29", "2005-2006"), ("86", "2006-2007"), ("204", "2007-2008"),
            ("243", "2008-2009"), ("259", "2009-2010"), ("306", "2010-2011"), ("370", "2011-2012"),
            ("372", "2012-2013"), ("375", "2013-2014"), ("378", "2014-2015"), ("382", "2015-2016"),
            ("385", "2016-2017"), ("386", "2017-2018"), ("395", "2018-2019"), ("410", "2019-2020"),
            ("414", "2020-2021"), ("419", "2021-2022"), ("421", "2022-2023"), ("423", "2023-2024"),
            ("425", "2024-2025"),
        ],
    },
}


def fetch_season(admin_id: str, comp_id: str) -> dict:
    params = base64.b64encode(f"&CompId={comp_id}".encode()).decode()
    url = f"{WIDGET_BASE.format(admin_id=admin_id)}?params={params}"
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    text = r.text
    start = text.index("(") + 1
    end = text.rindex(")")
    data = json.loads(text[start:end])
    return data


def main():
    log_lines = []
    for comp_key, comp in COMPETITIONS.items():
        out_dir = os.path.join(HERE, comp_key)
        os.makedirs(out_dir, exist_ok=True)
        admin_id = comp["admin_id"]
        n = len(comp["seasons"])
        for i, (comp_id, season_label) in enumerate(comp["seasons"]):
            out_path = os.path.join(out_dir, f"{season_label}.json")
            if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
                print(f"[{comp_key}] [{i+1}/{n}] {season_label} (CompId={comp_id}) already fetched, skipping")
                continue
            try:
                data = fetch_season(admin_id, comp_id)
                content_len = len(data.get("content", ""))
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(data, f)
                msg = f"[{comp_key}] [{i+1}/{n}] {season_label} (CompId={comp_id}): OK, {content_len} chars"
                print(msg)
                log_lines.append(msg)
            except Exception as e:
                msg = f"[{comp_key}] [{i+1}/{n}] {season_label} (CompId={comp_id}): ERROR {e}"
                print(msg)
                log_lines.append(msg)
            time.sleep(DELAY)

    log_path = os.path.join(HERE, "..", "..", "logs", "epcr_fetch.log")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")
    print(f"\nDone. Log appended to {log_path}")


if __name__ == "__main__":
    main()
