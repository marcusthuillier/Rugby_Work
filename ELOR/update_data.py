"""
update_data.py
Entry point: fetches new match results, re-executes the ELO notebook, then
regenerates the derived stats (history/era/upsets) that feed the dashboard.

Usage:
    python update_data.py
"""

import subprocess
import sys


def run(command: list[str], label: str) -> bool:
    print(f"\n{'='*60}")
    print(f"Running {label}...")
    print('='*60)
    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        print(f"\nERROR: {label} exited with code {result.returncode}")
        return False
    return True


if __name__ == "__main__":
    steps = [
        ([sys.executable, "fetch_results.py"], "fetch_results.py"),
        (["jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", "main.ipynb"],
         "main.ipynb (in place)"),
        ([sys.executable, "elo_over_time.py"], "elo_over_time.py"),
        ([sys.executable, "era_comparison.py"], "era_comparison.py"),
        ([sys.executable, "upsets.py"], "upsets.py"),
    ]

    for command, label in steps:
        if not run(command, label):
            sys.exit(1)

    print("\nDone. All ELO data and dashboard inputs are up to date.")
