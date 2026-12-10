"""
Download the hyperspectral cubes of the first species of the rice seed dataset into
data/rice_seeds/, without downloading the whole 17.3 GB archive.

Source: Zenodo record 3241923, "RGB and VIS/NIR Hyperspectral Imaging Data for 90 Rice Seed
Varieties", DOI 10.5281/zenodo.3241923, CC-BY 4.0; described in Fabiyi et al., "Varietal
classification of rice seeds using RGB and hyperspectral images", IEEE Access 8 (2020),
DOI 10.1109/ACCESS.2020.2969847.

The record is a single zip. Zenodo answers HTTP range requests, so the script reads the zip's
central directory remotely and extracts only: index.csv, wavelengths.csv, the ENVI cubes
(.hdr/.raw) of the first --n-species species in index.csv order (two bundles of 48 kernels
each), and the dark reference black.hdr/.raw of every batch folder they belong to. The RGB
.jpg files are skipped. zipfile checks the CRC-32 of every extracted member.

Writes output/download_rice_seeds.json: record, date, species, and per file its size and SHA-256.

Run from the repository root:
    python -m scripts.download_rice_seeds [--n-species 10]
"""
import argparse
import csv
import hashlib
import http.client
import io
import json
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

RECORD = "https://zenodo.org/records/3241923"
URL = (RECORD + "/files/RGB%20and%20VIS-NIR%20HSI%20Data%20for%2090%20Rice%20Seed%20Varieties.zip"
       "?download=1")
PREFIX = "RGB and VIS-NIR HSI Data for 90 Rice Seed Varieties/"
ROOT = Path("data/rice_seeds")
MANIFEST = Path("output/download_rice_seeds.json")
CHUNK = 16 << 20   # bytes fetched per range request
RETRIES = 5        # attempts per range request (Zenodo connections drop occasionally)


class HttpRangeFile(io.RawIOBase):
    """
    Read-only seekable view of a remote file, fetched by HTTP range requests of CHUNK bytes.

    Parameters
    ----------
    url : str
        URL of a server answering range requests with 206 Partial Content.
    """

    def __init__(self, url: str):
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as response:
            self.size = int(response.headers["Content-Length"])
        self.url, self.pos = url, 0
        self.cache_start, self.cache = 0, b""

    def seekable(self) -> bool:
        """Return True: seek is supported."""
        return True

    def readable(self) -> bool:
        """Return True: read is supported."""
        return True

    def tell(self) -> int:
        """Return the current position in bytes."""
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        """Move the current position, as io.IOBase.seek."""
        self.pos = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence] + offset
        return self.pos

    def read(self, n: int = -1) -> bytes:
        """
        Read up to n bytes from the current position (all remaining bytes if n < 0).

        Parameters
        ----------
        n : int, optional
            Number of bytes.

        Returns
        -------
        bytes
            The bytes read; empty at end of file.

        Raises
        ------
        RuntimeError
            If the server does not answer with 206 Partial Content.
        """
        end = self.size if n < 0 else min(self.size, self.pos + n)
        if end <= self.pos:
            return b""
        cache_end = self.cache_start + len(self.cache)
        if not (self.cache_start <= self.pos and end <= cache_end):
            fetch_end = min(self.size, max(end, self.pos + CHUNK))
            request = urllib.request.Request(self.url,
                                             headers={"Range": f"bytes={self.pos}-{fetch_end - 1}"})
            for attempt in range(RETRIES):
                try:
                    with urllib.request.urlopen(request, timeout=120) as response:
                        if response.status != 206:
                            raise RuntimeError(f"expected 206 Partial Content, got {response.status}")
                        self.cache_start, self.cache = self.pos, response.read()
                    break
                except (http.client.IncompleteRead, OSError) as error:   # dropped connection
                    if attempt == RETRIES - 1:
                        raise
                    print(f"  retry {attempt + 1} after {error!r}", flush=True)
                    time.sleep(5 * (attempt + 1))
        data = self.cache[self.pos - self.cache_start:end - self.cache_start]
        self.pos += len(data)
        return data


def main() -> None:
    """
    Select, extract and checksum the members, and write the manifest.

    Raises
    ------
    RuntimeError
        If a selected member is missing from the archive.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--n-species", type=int, default=10)
    args = parser.parse_args()

    archive = zipfile.ZipFile(HttpRangeFile(URL))
    names = set(archive.namelist())
    index_rows = list(csv.DictReader(io.StringIO(archive.read(PREFIX + "index.csv").decode("utf-8"))))
    species = list(dict.fromkeys(row["Species Full Name"] for row in index_rows))[:args.n_species]
    rows = [row for row in index_rows if row["Species Full Name"] in species]
    folders = sorted({row["Folder"] for row in rows})
    members = ["index.csv", "wavelengths.csv"]
    members += [f"{row['Folder']}/{row['File Name']}{ext}" for row in rows for ext in (".hdr", ".raw")]
    members += [f"{folder}/black{ext}" for folder in folders for ext in (".hdr", ".raw")]
    missing = [m for m in members if PREFIX + m not in names]
    if missing:
        raise RuntimeError(f"members not in the archive: {missing}")

    files = {}
    for k, member in enumerate(members):
        target = ROOT / member
        target.parent.mkdir(parents=True, exist_ok=True)
        info = archive.getinfo(PREFIX + member)
        if not (target.exists() and target.stat().st_size == info.file_size):
            print(f"[{k + 1}/{len(members)}] {member} ({info.compress_size / 1e6:.0f} MB)", flush=True)
            with archive.open(info) as source, open(target, "wb") as sink:   # CRC-32 checked on read
                shutil.copyfileobj(source, sink, CHUNK)
        sha256 = hashlib.sha256()
        with open(target, "rb") as f:
            while block := f.read(1 << 20):
                sha256.update(block)
        files[member] = {"bytes": info.file_size, "zip_crc32": f"{info.CRC:08x}",
                         "sha256": sha256.hexdigest()}

    manifest = {
        "record": RECORD, "doi": "10.5281/zenodo.3241923", "license": "CC-BY-4.0",
        "downloaded": time.strftime("%Y-%m-%d %H:%M:%S"), "n_species": len(species),
        "species": species, "folders": folders, "n_files": len(files),
        "bytes": sum(f["bytes"] for f in files.values()), "files": files,
    }
    MANIFEST.parent.mkdir(exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2))
    print(f"done: {len(files)} files, {manifest['bytes'] / 1e9:.2f} GB, manifest {MANIFEST}")


if __name__ == "__main__":
    sys.exit(main())
