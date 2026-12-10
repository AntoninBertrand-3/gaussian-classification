"""
Download the HyperLeaf2024 hyperspectral leaf cubes of selected cultivars into data/hyperleaf/.

Source: Kaggle competition HyperLeaf2024 (FGVC11, CVPR 2024 workshop), Laprade et al.,
"HyperLeaf2024 - A Hyperspectral Imaging Dataset for Classification and Regression of Wheat
Leaves", CVPRW 2024. Requires a Kaggle token and the competition rules accepted.

Only the labelled training leaves (train.csv) of the --cultivars are fetched, one file per leaf
(images/<ImageId>.tiff, ~6.9 MB), through one authenticated Kaggle API session. Files already on
disk are skipped. Writes output/download_hyperleaf.json: competition, date, cultivars, and per file
its size and SHA-256.

Run from the repository root (train.csv must already be in data/hyperleaf/):
    python -u -m scripts.download_hyperleaf [--cultivars Heerup Rembrandt] [--limit N]
"""
import argparse
import csv
import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

COMPETITION = "HyperLeaf2024"
ROOT = Path("data/hyperleaf")
MANIFEST = Path("output/download_hyperleaf.json")
CULTIVARS = ("Heerup", "Kvium", "Rembrandt", "Sheriff")
RETRIES = 5


def main() -> None:
    """
    Select the leaves, download the missing cubes, checksum them and write the manifest.

    Raises
    ------
    ValueError
        If a cultivar name is unknown.
    RuntimeError
        If a file is still missing after the download.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cultivars", nargs="+", default=["Heerup", "Rembrandt"])
    parser.add_argument("--limit", type=int, help="download at most this many leaves (for timing)")
    args = parser.parse_args()
    unknown = set(args.cultivars) - set(CULTIVARS)
    if unknown:
        raise ValueError(f"unknown cultivars {sorted(unknown)}, expected some of {CULTIVARS}")

    from kaggle.api.kaggle_api_extended import KaggleApi   # authenticates from ~/.kaggle
    api = KaggleApi()
    api.authenticate()

    with open(ROOT / "train.csv", newline="", encoding="utf-8") as f:
        rows = [row for row in csv.DictReader(f) if any(row[c] == "1" for c in args.cultivars)]
    rows = rows[:args.limit] if args.limit else rows
    images = ROOT / "images"
    images.mkdir(parents=True, exist_ok=True)

    files, t0, fetched = {}, time.perf_counter(), 0
    for k, row in enumerate(rows):
        name = f"images/{row['ImageId']}.tiff"
        target = ROOT / name
        if not target.exists():
            for attempt in range(RETRIES):
                try:
                    # the API recreates the images/ subfolder under path
                    api.competition_download_file(COMPETITION, name, path=str(ROOT), quiet=True)
                    break
                except Exception as error:   # network or API error: retry, then give up
                    if attempt == RETRIES - 1:
                        raise
                    print(f"  retry {attempt + 1} for {name} after {error!r}", flush=True)
                    time.sleep(5 * (attempt + 1))
            archive = images / f"{target.name}.zip"
            if archive.exists():                     # the API may wrap a file in a zip
                with zipfile.ZipFile(archive) as z:
                    z.extract(target.name, images)
                archive.unlink()
            if not target.exists():
                raise RuntimeError(f"{name} missing after download")
            fetched += 1
        sha256 = hashlib.sha256(target.read_bytes()).hexdigest()
        files[name] = {"bytes": target.stat().st_size, "sha256": sha256}
        if (k + 1) % 20 == 0 or k + 1 == len(rows):
            elapsed = time.perf_counter() - t0
            mb = sum(f["bytes"] for f in files.values()) / 1e6
            print(f"[{k + 1}/{len(rows)}] {fetched} fetched, {mb:.0f} MB on disk, {elapsed:.0f} s", flush=True)

    manifest = {
        "competition": COMPETITION, "downloaded": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cultivars": args.cultivars, "n_files": len(files),
        "bytes": sum(f["bytes"] for f in files.values()), "files": files,
    }
    if not args.limit:
        MANIFEST.parent.mkdir(exist_ok=True)
        MANIFEST.write_text(json.dumps(manifest, indent=1))
    print(f"done: {len(files)} files, {manifest['bytes'] / 1e9:.2f} GB")


if __name__ == "__main__":
    sys.exit(main())
