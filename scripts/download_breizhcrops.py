"""
Download the BreizhCrops L1C 2017 data (regions frh01-frh04) into data/breizhcrops/.

Source: the official BreizhCrops S3 bucket, as referenced by the BreizhCrops package
(https://github.com/dl4sits/BreizhCrops, commit 6de796e, breizhcrops/datasets/urls.py).
For each region it downloads the index CSV and the H5 archive, checks the H5 size against
the package's FILESIZES, then deletes the archive. Partial downloads are resumed.

Run from the repository root:
    python -m scripts.download_breizhcrops
"""
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

BASE_URL = "https://breizhcrops.s3.eu-central-1.amazonaws.com"
REGIONS = ["frh01", "frh02", "frh03", "frh04"]
# Expected H5 sizes in bytes, from BreizhCrops FILESIZES[2017]["L1C"].
H5_SIZES = {"frh01": 2559635960, "frh02": 2253658856, "frh03": 2493572704, "frh04": 1555075632}
ROOT = Path("data/breizhcrops/2017/L1C")


def download(url: str, path: Path, chunk: int = 1 << 20, max_retries: int = 20) -> None:
    """
    Download a file over HTTP, resuming a partial download if one exists and resuming again
    (HTTP Range request) whenever the connection drops.

    Parameters
    ----------
    url : str
        Source URL.
    path : Path
        Destination file. A partial file at path + '.part' is resumed.
    max_retries : int, optional
        Number of reconnections allowed after a dropped connection (default 20).

    Raises
    ------
    RuntimeError
        If the downloaded size still differs from the Content-Length announced by the server
        after max_retries reconnections.
    """
    part = path.with_name(path.name + ".part")
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as r:
        total = int(r.headers["Content-Length"])
    t0, last = time.time(), 0.0
    for attempt in range(max_retries + 1):
        done = part.stat().st_size if part.exists() else 0
        if done >= total:
            break
        if attempt:
            print(f"  {path.name}: connection dropped at {done / total:.1%}, "
                  f"resuming (retry {attempt}/{max_retries})", flush=True)
            time.sleep(5)
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"})
            with urllib.request.urlopen(request, timeout=60) as r, open(part, "ab") as f:
                while block := r.read(chunk):
                    f.write(block)
                    done += len(block)
                    if time.time() - last > 30:
                        last = time.time()
                        print(f"  {path.name}: {done / total:6.1%} of {total / 1e9:.2f} GB "
                              f"({time.time() - t0:.0f} s)", flush=True)
        except OSError as error:  # URLError, timeouts and connection resets are OSErrors
            print(f"  {path.name}: {error}", flush=True)
    if part.stat().st_size != total:
        raise RuntimeError(f"{path.name}: got {part.stat().st_size} bytes, expected {total}")
    part.rename(path)


def main() -> None:
    """
    Download the index files, the class mapping and the H5 databases of frh01-frh04.

    Raises
    ------
    RuntimeError
        If an extracted H5 file does not have the size expected by the BreizhCrops package.
    """
    ROOT.mkdir(parents=True, exist_ok=True)
    for name in ["classmapping.csv", "codes.csv"]:
        if not (ROOT.parents[1] / name).exists():
            download(f"{BASE_URL}/{name}", ROOT.parents[1] / name)
    for region in REGIONS:
        h5 = ROOT / f"{region}.h5"
        index = ROOT / f"{region}.csv"
        if not index.exists():
            download(f"{BASE_URL}/2017/L1C/{region}.csv", index)
        if h5.exists() and h5.stat().st_size == H5_SIZES[region]:
            print(f"{region}: already present", flush=True)
            continue
        archive = ROOT / f"{region}.h5.tar.gz"
        if not archive.exists():
            print(f"{region}: downloading", flush=True)
            download(f"{BASE_URL}/2017/L1C/{region}.h5.tar.gz", archive)
        print(f"{region}: extracting", flush=True)
        with tarfile.open(archive, "r:gz") as tar:
            members = tar.getmembers()
            if [m.name for m in members] != [f"{region}.h5"]:
                raise RuntimeError(f"{archive.name}: unexpected content {[m.name for m in members]}")
            tar.extractall(ROOT, filter="data")
        if h5.stat().st_size != H5_SIZES[region]:
            raise RuntimeError(f"{h5.name}: size {h5.stat().st_size}, expected {H5_SIZES[region]}")
        archive.unlink()
        print(f"{region}: done ({h5.stat().st_size / 1e9:.2f} GB)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
