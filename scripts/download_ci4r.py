"""
Download the CI4R-MULTI3 micro-Doppler spectrograms of one sensor into data/ci4r/.

Source: Laboratory of Computational Intelligence for Radar (S. Z. Gurbuz),
https://github.com/ci4r/CI4R-Activity-Recognition-datasets ("cross-frequency" dataset: 11 human
activities recorded simultaneously by 77 GHz FMCW, 24 GHz FMCW and XeThru UWB radars). Found
through spdnet-datasets (src/spdnet_datasets/radar_microdoppler/ci4r.py). No licence is stated.

The spectrograms (PNG, jet colour map, no axes) are objects of the public Google Cloud Storage
bucket BUCKET, read without an account through its JSON API; the listing gives the MD5 of every
object, checked after download. Files already on disk with the right MD5 are skipped. Writes
output/download_ci4r_<sensor>.json: bucket, date, per file its size, MD5 and SHA-256.

Run from the repository root:
    python -u -m scripts.download_ci4r [--sensor 77GHz]
"""
import argparse
import base64
import hashlib
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

BUCKET = "cross-frequency_dataset"
LIST_API = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
PREFIX = "Spectrograms/"
SENSORS = ("77GHz", "24GHz", "Xethru")
ROOT = Path("data/ci4r")
TIMEOUT, RETRIES = 60, 5


def list_bucket(sensor: str) -> list[tuple[str, str, int]]:
    """
    List the PNG objects of one sensor folder of the bucket.

    Parameters
    ----------
    sensor : str
        One of SENSORS.

    Returns
    -------
    list of (str, str, int)
        Object name, MD5 (hex) and size in bytes of every PNG file.
    """
    prefix = f"{PREFIX}11_class_activity_data/{sensor}/"
    items, token = [], None
    while True:
        query = {"prefix": prefix, "fields": "nextPageToken,items(name,md5Hash,size)"}
        if token:
            query["pageToken"] = token
        with urllib.request.urlopen(f"{LIST_API}?{urllib.parse.urlencode(query)}", timeout=TIMEOUT) as r:
            page = json.load(r)
        items += [(i["name"], base64.b64decode(i["md5Hash"]).hex(), int(i["size"]))
                  for i in page.get("items", []) if i["name"].endswith(".png")]
        token = page.get("nextPageToken")
        if not token:
            return items


def main() -> None:
    """
    List the sensor's spectrograms, download the missing ones, check their MD5, write the manifest.

    Raises
    ------
    RuntimeError
        If a downloaded file does not match the MD5 of the listing after RETRIES attempts.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sensor", default="77GHz", choices=SENSORS)
    args = parser.parse_args()

    items = list_bucket(args.sensor)
    print(f"{len(items)} {args.sensor} images listed, {sum(s for _, _, s in items) / 1e6:.0f} MB", flush=True)
    files, t0 = {}, time.perf_counter()
    for k, (name, md5, size) in enumerate(items):
        target = ROOT / name[len(PREFIX):]
        target.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(RETRIES + 1):
            if target.exists() and hashlib.md5(target.read_bytes()).hexdigest() == md5:
                break
            if attempt == RETRIES:
                raise RuntimeError(f"{name}: MD5 mismatch after {RETRIES} attempts")
            url = f"https://storage.googleapis.com/{BUCKET}/{urllib.parse.quote(name)}"
            try:
                with urllib.request.urlopen(url, timeout=TIMEOUT) as r:
                    target.write_bytes(r.read())
            except OSError as error:                          # network error: retry
                print(f"  retry {attempt + 1} for {name} after {error!r}", flush=True)
                time.sleep(5 * (attempt + 1))
        content = target.read_bytes()
        files[str(target.relative_to(ROOT)).replace("\\", "/")] = dict(
            size=len(content), md5=md5, sha256=hashlib.sha256(content).hexdigest())
        if (k + 1) % 100 == 0:
            print(f"  {k + 1}/{len(items)} ({time.perf_counter() - t0:.0f} s)", flush=True)

    manifest = dict(source=f"gs://{BUCKET}/{PREFIX}11_class_activity_data/{args.sensor}/",
                    page="https://github.com/ci4r/CI4R-Activity-Recognition-datasets",
                    licence="none stated", date=time.strftime("%Y-%m-%d"), sensor=args.sensor,
                    n_files=len(files), total_bytes=sum(f["size"] for f in files.values()),
                    md5_checked_against="bucket listing", files=files)
    out = Path(f"output/download_ci4r_{args.sensor}.json")
    out.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"{len(files)} files checked, manifest {out}, {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
