"""
Download the wheat disease data of the ICPR 2026 Kaggle competition "Beyond Visible Spectrum:
AI for Agriculture" (task 1) into data/wheat_disease/.

Source: https://www.kaggle.com/competitions/beyond-visible-spectrum-ai-for-agriculture-2026,
as used by spdnet-datasets (src/spdnet_datasets/hyperspectral/kaggle_wheat.py). Requires a Kaggle
access token (~/.kaggle/access_token or KAGGLE_API_TOKEN) and the competition rules accepted with
the same account. The data fall under the competition rules: they are never versioned.

No checksum is published, so the script records one: it writes output/download_wheat_disease.json
with the archive's SHA-256, the download date and, per folder, the number of files and bytes.

Run from the repository root:
    python -m scripts.download_wheat_disease
"""
import hashlib
import json
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

COMPETITION = "beyond-visible-spectrum-ai-for-agriculture-2026"
ROOT = Path("data/wheat_disease")
MANIFEST = Path("output/download_wheat_disease.json")


def main() -> None:
    """
    Download the competition archive, check and extract it, and write the manifest.

    Raises
    ------
    RuntimeError
        If the archive contains an absolute path or a path escaping ROOT.
    """
    ROOT.mkdir(parents=True, exist_ok=True)
    archive = ROOT / f"{COMPETITION}.zip"
    if not archive.exists():
        api = KaggleApi()
        api.authenticate()
        print("downloading", flush=True)
        api.competition_download_files(COMPETITION, path=str(ROOT), quiet=False)
    sha256 = hashlib.sha256()
    with open(archive, "rb") as f:
        while block := f.read(1 << 20):
            sha256.update(block)

    with zipfile.ZipFile(archive) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
        for info in infos:
            target = (ROOT / info.filename).resolve()
            if Path(info.filename).is_absolute() or ROOT.resolve() not in target.parents:
                raise RuntimeError(f"unsafe path in archive: {info.filename}")
        print(f"extracting {len(infos)} files", flush=True)
        z.extractall(ROOT)

    counts, sizes = Counter(), Counter()
    for info in infos:
        folder = str(Path(info.filename).parent).replace("\\", "/")
        counts[folder] += 1
        sizes[folder] += info.file_size
    manifest = {
        "competition": COMPETITION,
        "downloaded": time.strftime("%Y-%m-%d %H:%M:%S"),
        "archive": archive.name,
        "archive_bytes": archive.stat().st_size,
        "archive_sha256": sha256.hexdigest(),
        "n_files": len(infos),
        "extracted_bytes": sum(sizes.values()),
        "folders": {k: {"n_files": counts[k], "bytes": sizes[k]} for k in sorted(counts)},
    }
    MANIFEST.parent.mkdir(exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2))
    archive.unlink()
    for folder, entry in manifest["folders"].items():
        print(f"  {folder}: {entry['n_files']} files, {entry['bytes'] / 1e6:.1f} MB")
    print(f"done: {manifest['n_files']} files, {manifest['extracted_bytes'] / 1e6:.1f} MB "
          f"(archive {manifest['archive_bytes'] / 1e6:.1f} MB), manifest {MANIFEST}")


if __name__ == "__main__":
    sys.exit(main())
