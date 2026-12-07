"""
Loading of the wheat disease hyperspectral patches (ICPR 2026 Kaggle competition
"Beyond Visible Spectrum: AI for Agriculture", task 1).

Files, as downloaded by scripts/download_wheat_disease.py into data/wheat_disease/:
    Kaggle_Prepared/{train,val}/HS/<Class>_hyper_<k>.tif    uint16 patches (32, 32, 125 or 126)

Band window and exclusions follow spdnet-datasets (commit 9900979,
src/spdnet_datasets/hyperspectral/kaggle_wheat.py): keep the first 125 bands, drop the first 8
and last 10 (noisy), p = 107; observations are the pixels that are not identically zero;
patches with no such pixel or fewer than 2p of them are excluded and counted.
"""
from pathlib import Path

import numpy as np
import tifffile
from fisher_rao.covariance import estimate_descriptors

CLASSES = ("Health", "Other", "Rust")
BANDS = slice(8, 125 - 10)   # band indices 8..114 of the first 125: p = 107
N_FEATURES = BANDS.stop - BANDS.start


def read_patch(path: str | Path) -> np.ndarray:
    """
    Read one HS patch and keep the band window BANDS.

    Parameters
    ----------
    path : str or Path
        Path of a (32, 32, 125 or 126) uint16 TIFF patch.

    Returns
    -------
    ndarray
        Pixels of shape (n_pixels, N_FEATURES), float64.

    Raises
    ------
    ValueError
        If the patch has fewer than 125 bands.
    """
    patch = tifffile.imread(path)
    if patch.ndim != 3 or patch.shape[2] < 125:
        raise ValueError(f"{path}: expected (rows, cols, >= 125) bands, got {patch.shape}")
    return patch[..., :125][..., BANDS].reshape(-1, N_FEATURES).astype(np.float64)


def load_descriptors(root: str | Path, part: str = "train", ddof: int = 0) -> dict:
    """
    Gaussian descriptors (sample mean and covariance of the valid pixels) of every patch.

    Parameters
    ----------
    root : str or Path
        Folder containing {train,val}/HS (data/wheat_disease/Kaggle_Prepared).
    part : {'train', 'val'}, optional
        Labelled train set (default) or unlabelled competition set.
    ddof : {0, 1}, optional
        Covariance denominator n_valid - ddof (default 0: 1/n, as spdnet-datasets).

    Returns
    -------
    dict
        'stems' (n,) str, 'labels' (n,) int64 index in CLASSES (-1 for 'val'),
        'means' (n, p), 'covariances' (n, p, p) SPD (checked by estimate_descriptors),
        'n_valid' (n,) int64, 'excluded_zero' and 'excluded_short' (lists of stems),
        in sorted file-name order.

    Raises
    ------
    ValueError
        If part is unknown, the folder is empty or a covariance is not SPD.
    """
    if part not in ("train", "val"):
        raise ValueError(f"part must be 'train' or 'val', got {part!r}")
    paths = sorted((Path(root) / part / "HS").glob("*.tif"))
    if not paths:
        raise ValueError(f"no .tif patch in {Path(root) / part / 'HS'}")
    stems, labels, means, covariances, n_valid = [], [], [], [], []
    excluded_zero, excluded_short = [], []
    for path in paths:
        X = read_patch(path)
        X = X[(X != 0).any(axis=1)]
        if len(X) == 0:
            excluded_zero.append(path.stem)
            continue
        if len(X) < 2 * N_FEATURES:
            excluded_short.append(path.stem)
            continue
        mu, Sigma = estimate_descriptors(X[None], ddof=ddof)
        stems.append(path.stem)
        labels.append(CLASSES.index(path.stem.split("_")[0]) if part == "train" else -1)
        means.append(mu[0])
        covariances.append(Sigma[0])
        n_valid.append(len(X))
    return dict(stems=np.array(stems), labels=np.array(labels, dtype=np.int64),
                means=np.array(means), covariances=np.array(covariances),
                n_valid=np.array(n_valid, dtype=np.int64),
                excluded_zero=excluded_zero, excluded_short=excluded_short)
