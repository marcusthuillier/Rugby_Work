"""
Builds data/rwc_history.json: the raw real pool compositions + real
knockout results for every Rugby World Cup 1987-2023, merged from
data/rwc_results/results_*.json into one file the browser can fetch.

Replaces the old escalating-gauntlet History Mode (build_history_mode.py /
history_mode.json). The new History Mode works exactly like Rugby World Cup
2027 mode: your XV replaces one real team in a real pool for that year and
plays a real run through the actual bracket — for every match not
involving your XV, the REAL historical result is used directly (traced from
this file at runtime in main.js), not re-simulated, since those results are
just historical fact regardless of your XV's presence in the pool.
"""
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
RESULTS_DIR = BASE / "rwc_results"

NATION_ALIASES = {
    "Western Samoa": "Samoa",
    "United States": "USA",
}


def norm(n):
    return NATION_ALIASES.get(n, n)


def norm_match(m):
    return {"winner": norm(m["winner"]), "loser": norm(m["loser"])}


def main():
    results = {}
    for f in RESULTS_DIR.glob("results_*.json"):
        results.update(json.loads(f.read_text(encoding="utf-8")))

    out = {}
    for year_str, t in sorted(results.items()):
        out[year_str] = {
            "pools": [
                {"pool": p["pool"], "teams": [norm(n) for n in p["standings"]]}
                for p in t["pools"]
            ],
            "quarterfinals": [norm_match(m) for m in t["quarterfinals"]],
            "semifinals": [norm_match(m) for m in t["semifinals"]],
            "final": norm_match(t["final"]),
            "champion": norm(t["final"]["winner"]),
        }

    (BASE / "rwc_history.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote rwc_history.json for {len(out)} tournaments")
    for year in sorted(out):
        pool_sizes = [len(p["teams"]) for p in out[year]["pools"]]
        print(f"  {year}: {len(out[year]['pools'])} pools, sizes {pool_sizes}, champion {out[year]['champion']}")


if __name__ == "__main__":
    main()
