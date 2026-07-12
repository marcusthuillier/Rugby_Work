"""
_fetch_kaggle.py
Pulls each target Kaggle dataset via kagglehub (works for public datasets
without explicit KAGGLE_USERNAME/KAGGLE_KEY in many cases) and copies the
downloaded files into raw/kaggle/<dataset-slug>/.
"""
import os
import shutil
import kagglehub

HERE = os.path.dirname(__file__)

DATASETS = [
    "lylebegbie/international-rugby-union-results-from-18712022",
    "patricknaylor/its-rugby-player-data",
    "cianmcgovernleahy/six-nations-historical-data",
    "simfour/rugby-6-nations-results-2000-2024",
    "danieljorna/6-nations-rugby-files",
    "oliviersportsdata/sample-world-rugby-master",
]

def main():
    results = {}
    for slug in DATASETS:
        dest = os.path.join(HERE, slug.split("/")[1])
        try:
            path = kagglehub.dataset_download(slug)
            if os.path.exists(dest):
                shutil.rmtree(dest)
            shutil.copytree(path, dest)
            files = os.listdir(dest)
            print(f"[OK] {slug} -> {dest} ({len(files)} files: {files})")
            results[slug] = "OK"
        except Exception as e:
            print(f"[FAIL] {slug}: {e}")
            results[slug] = f"FAIL: {e}"
    print("\nSummary:")
    for slug, status in results.items():
        print(f"  {slug}: {status}")

if __name__ == "__main__":
    main()
