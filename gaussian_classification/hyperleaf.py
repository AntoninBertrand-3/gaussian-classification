"""
Loading of the HyperLeaf2024 wheat leaf cubes (Kaggle competition HyperLeaf2024, Laprade et al.,
CVPRW 2024) and one Gaussian descriptor per leaf.

Files, as downloaded by scripts/download_hyperleaf.py into data/hyperleaf/:
    train.csv                  ImageId, GrainWeight, Gsw, PhiPS2, Fertilizer and the one-hot
                               cultivar columns Heerup, Kvium, Rembrandt, Sheriff
    images/<ImageId>.tiff      uint16 cube of shape (204 bands, 48 rows, 352 columns)

Each cube shows one leaf; the pixels outside the leaf are 0 in every band (checked on 21 cubes:
no pixel is 0 in some bands only). Leaf pixels = pixels nonzero in at least one band. Some leaf
pixels reach the uint16 maximum SATURATION in some bands (median 2.5 % of the leaf pixels, up to
92 % in one leaf of a 60-leaf sample): their values are clipped, so by default a pixel saturated
in any kept band is removed before estimating the Gaussian.
"""
import csv
from pathlib import Path

import numpy as np
import tifffile
from fisher_rao.covariance import estimate_descriptors

N_BANDS = 204
SATURATION = 65535
CULTIVARS = ("Heerup", "Kvium", "Rembrandt", "Sheriff")


def load_descriptors(root: str | Path, cultivars: list[str], bin_width: int = 4, ddof: int = 0,
                     drop_saturated: bool = True) -> dict:
    """
    Gaussian descriptor (sample mean and covariance of its pixels) of every training leaf of the
    given cultivars.

    The 204 bands are averaged in consecutive groups of bin_width, giving p = 204 / bin_width
    features per pixel; saturation is tested on the raw bands, before averaging.

    Parameters
    ----------
    root : str or Path
        Folder data/hyperleaf.
    cultivars : list of str
        Cultivar names among CULTIVARS; label k is the position in this list.
    bin_width : int, optional
        Number of adjacent bands averaged together (default 4: p = 51). Must divide N_BANDS.
    ddof : {0, 1}, optional
        Covariance denominator n_pixels - ddof (default 0: 1/n).
    drop_saturated : bool, optional
        Remove the leaf pixels equal to SATURATION in at least one band (default True).

    Returns
    -------
    dict
        'ids' (n,) str ImageId, 'labels' (n,) int64, 'fertilizer' (n,) float, 'n_leaf' (n,) int64
        leaf pixels, 'n_pixels' (n,) int64 pixels used, 'means' (n, p), 'covariances' (n, p, p)
        SPD (checked by estimate_descriptors), in train.csv order; 'excluded_short' lists the
        ids of the leaves with fewer than 2p usable pixels, which get no descriptor.

    Raises
    ------
    ValueError
        If bin_width does not divide N_BANDS, a cultivar is unknown, a cube has an unexpected
        shape, or a covariance is not SPD.
    """
    if N_BANDS % bin_width:
        raise ValueError(f"bin_width {bin_width} must divide {N_BANDS}")
    unknown = set(cultivars) - set(CULTIVARS)
    if unknown:
        raise ValueError(f"unknown cultivars {sorted(unknown)}, expected some of {CULTIVARS}")
    p = N_BANDS // bin_width
    with open(Path(root) / "train.csv", newline="", encoding="utf-8") as f:
        rows = [row for row in csv.DictReader(f) if any(row[c] == "1" for c in cultivars)]
    out = {k: [] for k in ("ids", "labels", "fertilizer", "n_leaf", "n_pixels", "means",
                           "covariances", "excluded_short")}
    for row in rows:
        cube = tifffile.imread(Path(root) / "images" / f"{row['ImageId']}.tiff")
        if cube.shape[0] != N_BANDS or cube.ndim != 3:
            raise ValueError(f"{row['ImageId']}: unexpected cube shape {cube.shape}")
        X = cube[:, (cube != 0).any(axis=0)].T                 # (n_leaf, N_BANDS) uint16
        n_leaf = len(X)
        if drop_saturated:
            X = X[(X < SATURATION).all(axis=1)]
        if len(X) < 2 * p:
            out["excluded_short"].append(row["ImageId"])
            continue
        X = X.astype(np.float64).reshape(len(X), p, bin_width).mean(axis=2)
        mu, Sigma = estimate_descriptors(X[None], ddof=ddof)
        out["ids"].append(row["ImageId"])
        out["labels"].append(next(k for k, c in enumerate(cultivars) if row[c] == "1"))
        out["fertilizer"].append(float(row["Fertilizer"]))
        out["n_leaf"].append(n_leaf)
        out["n_pixels"].append(len(X))
        out["means"].append(mu[0])
        out["covariances"].append(Sigma[0])
    return dict(ids=np.array(out["ids"]), labels=np.array(out["labels"], dtype=np.int64),
                fertilizer=np.array(out["fertilizer"]),
                n_leaf=np.array(out["n_leaf"], dtype=np.int64),
                n_pixels=np.array(out["n_pixels"], dtype=np.int64),
                means=np.array(out["means"]), covariances=np.array(out["covariances"]),
                excluded_short=out["excluded_short"])
