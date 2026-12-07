"""
Loading of the BreizhCrops L1C time series (Russwurm et al., ISPRS 2020).

Files, as downloaded by scripts/download_breizhcrops.py into data/breizhcrops/:
    classmapping.csv               crop code -> class id and name (9 classes)
    2017/L1C/<region>.csv          index: id, CODE_CULTU, path (H5 key), sequencelength, ...
    2017/L1C/<region>.h5           one dataset per parcel, shape (T, 17), float64

Column order of the H5 arrays is the raw order BANDS_H5 (checked on the data: column 1 is
near 0 in clear sky, which only fits B10, cirrus; column 15 takes the QA60 cloud bit values
1024 and 2048). The official package indexes these columns with another band list, which
permutes the 13 bands' names but selects the same 13 columns; see docs/collas_protocol.md.
"""
import csv
from pathlib import Path

import h5py
import numpy as np

BANDS_H5 = ["B1", "B10", "B11", "B12", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9",
            "QA10", "QA20", "QA60", "doa"]
N_BANDS = 13  # spectral bands are the first 13 columns
QA60_COLUMN = BANDS_H5.index("QA60")
DATE_COLUMN = BANDS_H5.index("doa")
CLASSES = ["barley", "wheat", "rapeseed", "corn", "sunflower", "orchards", "nuts",
           "permanent meadows", "temporary meadows"]


def read_index(root: str | Path, region: str, year: int = 2017,
               level: str = "L1C") -> dict[str, np.ndarray]:
    """
    Read the index of one region, keeping the parcels whose crop code is in the class mapping
    and whose series is not empty, as the official BreizhCrops loader does.

    Parameters
    ----------
    root : str or Path
        Data root containing classmapping.csv and <year>/<level>/<region>.csv.
    region : str
        Region name, e.g. 'frh01', ..., 'frh04', 'belle-ile'.
    year : int, optional
        Acquisition year (default 2017).
    level : str, optional
        Sentinel-2 processing level (default 'L1C').

    Returns
    -------
    index : dict of ndarray
        'id' (int64), 'path' (str, H5 key), 'code' (str, crop code), 'label' (int64, class id
        in 0..8, see CLASSES), 'length' (int64, number of dates), 'meanQA60' (float64);
        all of shape (n_parcels,), in file order.
    """
    root = Path(root)
    with open(root / "classmapping.csv", encoding="utf-8-sig") as f:
        mapping = {row["code"]: int(row["id"]) for row in csv.DictReader(f)}
    with open(root / str(year) / level / f"{region}.csv", encoding="utf-8-sig") as f:
        rows = [row for row in csv.DictReader(f)
                if row["CODE_CULTU"] in mapping and int(row["sequencelength"]) > 0]
    return {
        "id": np.array([int(r["id"]) for r in rows], dtype=np.int64),
        "path": np.array([r["path"] for r in rows]),
        "code": np.array([r["CODE_CULTU"] for r in rows]),
        "label": np.array([mapping[r["CODE_CULTU"]] for r in rows], dtype=np.int64),
        "length": np.array([int(r["sequencelength"]) for r in rows], dtype=np.int64),
        "meanQA60": np.array([float(r["meanQA60"]) for r in rows]),
    }


def load_series(h5_path: str | Path, paths: np.ndarray) -> list[np.ndarray]:
    """
    Load raw parcel time series from a region's H5 file.

    Parameters
    ----------
    h5_path : str or Path
        Path of <region>.h5.
    paths : ndarray of str
        H5 keys of the parcels (index['path']), shape (n_parcels,).

    Returns
    -------
    series : list of ndarray
        One array per parcel, shape (T_i, 17), columns BANDS_H5: 13 TOA reflectances
        (x 1e4), QA10, QA20, QA60, acquisition date (ns since epoch, as float).
    """
    with h5py.File(h5_path, "r") as f:
        return [f[p][()] for p in paths]


def sample_dates(series: list[np.ndarray], n_dates: int,
                 rng: np.random.Generator) -> np.ndarray:
    """
    Draw n_dates acquisition dates per parcel and return the 13 scaled reflectances, as the
    default transform of the BreizhCrops package (reflectance x 1e-4; dates drawn uniformly
    without replacement, with replacement if the series is shorter; drawn dates sorted).

    Parameters
    ----------
    series : list of ndarray
        Raw series from load_series, shapes (T_i, 17).
    n_dates : int
        Number of dates per parcel (45 in Collas et al.).
    rng : numpy.random.Generator
        Seeded generator; the official package uses the unseeded global NumPy state.

    Returns
    -------
    batches : ndarray
        Reflectances of shape (n_parcels, n_dates, 13), columns in BANDS_H5 order,
        dates in increasing order.
    """
    batches = np.empty((len(series), n_dates, N_BANDS))
    for k, X in enumerate(series):
        idx = np.sort(rng.choice(len(X), n_dates, replace=len(X) < n_dates))
        batches[k] = X[idx, :N_BANDS] * 1e-4
    return batches
