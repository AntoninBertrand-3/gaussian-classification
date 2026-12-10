"""
Loading of the CI4R-MULTI3 micro-Doppler spectrograms (Gurbuz lab, "cross-frequency" dataset,
https://github.com/ci4r/CI4R-Activity-Recognition-datasets) and one Gaussian descriptor per
recording.

Files, as downloaded by scripts/download_ci4r.py into data/ci4r/:
    11_class_activity_data/<sensor>/<class>/<name>.png   RGB spectrogram, jet colour map, no axes

Only rendered images are distributed: rows are Doppler bins (top = highest Doppler), columns
are time; the colour encodes a value in [0, 1] of unknown physical scale (77 GHz images are
804 x 1475). The colour map is inverted by nearest entry of matplotlib's 256-entry jet table.
Rounded to uint8, entries 28-32 of that table share one colour, so the inversion is exact only
up to 2/255 there (checked in test_ci4r).

Descriptor of a recording: the central `band` fraction of the Doppler rows is averaged into p
contiguous bins, giving X of shape (T, p) (time columns x Doppler bins), and N(mu, Sigma) is the
sample mean and covariance of the T columns. Consecutive columns are strongly correlated, so the
effective sample size is far below T.

Participant: characters 7-8 of the file name (convention of spdnet-datasets, file
src/spdnet_datasets/radar_microdoppler/ci4r.py, with code "00" merged into "14", same date);
the repository does not document it. Exact duplicates (same MD5, "copy" files) are dropped,
keeping the file whose name has no "copy".
"""
import hashlib
from pathlib import Path

import numpy as np
from fisher_rao.covariance import estimate_descriptors
from matplotlib import colormaps
from PIL import Image
from scipy.spatial import cKDTree

CLASSES = ("Away", "Bend", "Crawl", "Kneel", "Limp", "Pick", "SStep", "Scissor", "Sit", "Toes",
           "Towards")
JET = colormaps["jet"](np.linspace(0, 1, 256))[:, :3] * 255          # (256, 3)


def jet_to_values(rgb: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Invert the jet colour map of a spectrogram image.

    Parameters
    ----------
    rgb : ndarray
        Image, shape (H, W, 3) or (H, W, 4), uint8.

    Returns
    -------
    values : ndarray
        Value in [0, 1] of every pixel (index of the nearest jet entry / 255), shape (H, W).
    max_distance : float
        Largest Euclidean RGB distance between a pixel and its nearest jet entry (0 for an exact
        jet image; the 256 entries are about 4 RGB units apart).
    """
    rgb = np.asarray(rgb)[..., :3].astype(np.int64)
    code = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]      # one integer per colour
    codes, inverse = np.unique(code.ravel(), return_inverse=True)
    colours = np.stack([codes >> 16, (codes >> 8) & 255, codes & 255], axis=1).astype(np.float64)
    distance, index = cKDTree(JET).query(colours)
    return (index / 255.0)[inverse].reshape(code.shape), float(distance.max())


def load_descriptors(root: str | Path, sensor: str = "77GHz", band: float = 0.5, p: int = 64,
                     ddof: int = 0) -> dict:
    """
    Gaussian descriptor of every distinct spectrogram of one sensor.

    Parameters
    ----------
    root : str or Path
        Folder data/ci4r.
    sensor : str, optional
        Sub-folder of 11_class_activity_data (default "77GHz").
    band : float, optional
        Central fraction of the Doppler rows kept, in (0, 1] (default 0.5).
    p : int, optional
        Number of Doppler bins after averaging, the Gaussian dimension (default 64).
    ddof : {0, 1}, optional
        Covariance denominator T - ddof (default 0: 1/T).

    Returns
    -------
    dict
        'files' (n,) str paths relative to the sensor folder, 'labels' (n,) int64 indices in
        CLASSES, 'participants' (n,) str, 'n_time' (n,) int64 columns T, 'means' (n, p),
        'covariances' (n, p, p) SPD (checked by estimate_descriptors), 'max_jet_distance' (n,)
        float, sorted by file; 'duplicates' lists the dropped exact copies and
        'constant_bin' the recordings with a Doppler bin constant over time (singular
        covariance), which get no descriptor.

    Raises
    ------
    FileNotFoundError
        If the sensor folder is missing.
    ValueError
        If a class folder is unknown, the band keeps fewer than p rows, T < 2p, or a covariance
        without constant bin is not SPD.
    """
    folder = Path(root) / "11_class_activity_data" / sensor
    if not folder.is_dir():
        raise FileNotFoundError(f"no spectrogram folder {folder}")
    files = sorted(folder.glob("*/*.png"), key=lambda f: ("copy" in f.name, f.parent.name, f.name))
    out = {k: [] for k in ("files", "labels", "participants", "n_time", "means", "covariances",
                           "max_jet_distance", "duplicates", "constant_bin")}
    seen = set()
    for f in files:
        name = f"{f.parent.name}/{f.name}"
        if f.parent.name not in CLASSES:
            raise ValueError(f"unknown class folder {f.parent.name}")
        md5 = hashlib.md5(f.read_bytes()).hexdigest()
        if md5 in seen:
            out["duplicates"].append(name)
            continue
        seen.add(md5)
        values, max_distance = jet_to_values(np.asarray(Image.open(f).convert("RGB")))
        values = values[::-1]                                  # row 0 = most negative Doppler
        h = int(round(values.shape[0] * band))
        if h < p:
            raise ValueError(f"band {band} keeps {h} Doppler rows, fewer than p = {p}")
        r0 = (values.shape[0] - h) // 2
        bins = np.array_split(values[r0:r0 + h], p)
        X = np.stack([rows.mean(axis=0) for rows in bins], axis=1)       # (T, p)
        if len(X) < 2 * p:
            raise ValueError(f"{name}: T = {len(X)} < 2p = {2 * p}")
        if any((rows == rows[:, :1]).all() for rows in bins):         # exact test, before rounding
            out["constant_bin"].append(name)
            continue
        mu, Sigma = estimate_descriptors(X[None], ddof=ddof)
        code = f.name[6:8]
        out["files"].append(name)
        out["labels"].append(CLASSES.index(f.parent.name))
        out["participants"].append("14" if code == "00" else code)
        out["n_time"].append(len(X))
        out["means"].append(mu[0])
        out["covariances"].append(Sigma[0])
        out["max_jet_distance"].append(max_distance)
    order = np.argsort(out["files"])
    return dict(files=np.array(out["files"])[order],
                labels=np.array(out["labels"], dtype=np.int64)[order],
                participants=np.array(out["participants"])[order],
                n_time=np.array(out["n_time"], dtype=np.int64)[order],
                means=np.array(out["means"])[order], covariances=np.array(out["covariances"])[order],
                max_jet_distance=np.array(out["max_jet_distance"])[order],
                duplicates=out["duplicates"], constant_bin=out["constant_bin"])
