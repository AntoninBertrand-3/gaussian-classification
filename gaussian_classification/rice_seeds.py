"""
Loading of the rice seed hyperspectral cubes (Zenodo 3241923, Fabiyi et al., IEEE Access 2020)
and one Gaussian descriptor per kernel.

Files, as downloaded by scripts/download_rice_seeds.py into data/rice_seeds/:
    index.csv, wavelengths.csv (256 bands, 383-1006 nm)
    <batch folder>/<File Name>.hdr/.raw    ENVI cube, uint16 little endian, BIL interleave,
                                           931 lines x 256 bands x 336 samples, 12-bit counts

Each cube holds one bundle of 48 kernels of one species on a dark background, laid out in an
8 x 6 grid in its upper part, then a spectralon tile and other objects below.

Segmentation (per cube): image = mean over the 256 bands; tile start = first row whose mean
exceeds TILE_FACTOR times the median of the image; kernel area = rows above tile start -
TILE_MARGIN (the tile edge ramps up over a few rows) without the EDGE_COLUMNS first and last
columns (a bright paper edge appears there in some cubes); kernels = connected components
(4-connectivity) of the pixels above the Otsu threshold of the kernel area, components of fewer
than MIN_PIXELS pixels being discarded as fragments, and components whose bounding box exceeds
MAX_EXTENT rows or columns being discarded as non-kernel objects (thin bright vertical lines near
the left border, a paper label against the right border, both seen in the first 10 species).
Exactly 48 kernels are required; they are numbered in reading order of the grid.

Radiometry (load_descriptors, calibrate=True): reflectance x -> (x - dark) / (white - dark) per
band and sample (column), with dark = mean over lines of the batch folder's black.raw and
white = mean over the interior rows of the cube's spectralon tile (TILE_EDGE rows cut at each
end of the bright run). Within one cube and one column this is an invertible affine map, under
which d_F is invariant; it matters between cubes (illumination drift between batches) and
between columns (detector nonuniformity). The tile saturates (count SATURATION) in bands 89-133
of most cubes, where no white reference exists: those bands must be dropped (drop_bands) when
calibrating, which is checked. With calibrate=False the raw counts are used as recorded.
"""
import csv
from pathlib import Path

import numpy as np
from fisher_rao.covariance import estimate_descriptors
from scipy import ndimage

N_BANDS = 256
N_KERNELS = 48
GRID_ROWS, GRID_COLS = 8, 6
TILE_FACTOR = 3.0   # the tile is ~6x brighter than the background, kernels ~2-3x
TILE_MARGIN = 20    # rows; kernels end ~30 rows above the tile, its edge ramps over ~6 rows
EDGE_COLUMNS = 8    # columns; kernels start ~15 columns from the border
MIN_PIXELS = 100    # kernels have ~160-650 pixels, fragments < 90 (first 10 species, 20 cubes)
MAX_EXTENT = 80     # pixels; kernel boxes are at most 55 x 30, the lines and labels >= 87 rows
                    # high (first 10 species, 20 cubes)
TILE_EDGE = 8       # rows cut at each end of the tile for the white reference (edge ramps ~6 rows)
SATURATION = 4095   # 12-bit sensor
SATURATED_BANDS = (88, 134)  # half-open band range holding every saturated tile band (89-133)
                             # of the first 10 species, aligned on pairs of bands


def read_cube(hdr_path: str | Path) -> np.ndarray:
    """
    Memory-map an ENVI cube of the dataset after checking its header.

    Parameters
    ----------
    hdr_path : str or Path
        Path of the .hdr file; the data are in the .raw file with the same stem.

    Returns
    -------
    ndarray
        Read-only uint16 memmap of shape (lines, N_BANDS, samples) (BIL order).

    Raises
    ------
    ValueError
        If the header does not describe a uint16 little-endian BIL cube of N_BANDS bands.
    """
    hdr_path = Path(hdr_path)
    header = {}
    for line in hdr_path.read_text().splitlines():
        key, sep, value = line.partition("=")
        if sep and not value.strip().startswith("{"):
            header[key.strip().lower()] = value.strip()
    expected = {"data type": "12", "interleave": "bil", "byte order": "0", "header offset": "0",
                "bands": str(N_BANDS)}
    wrong = {k: header.get(k) for k, v in expected.items() if header.get(k) != v}
    if wrong:
        raise ValueError(f"{hdr_path}: unexpected header fields {wrong}")
    shape = (int(header["lines"]), N_BANDS, int(header["samples"]))
    return np.memmap(hdr_path.with_suffix(".raw"), dtype="<u2", mode="r", shape=shape)


def otsu_threshold(values: np.ndarray, n_bins: int = 256) -> float:
    """
    Otsu threshold: the cut maximizing the between-class variance of a histogram.

    Parameters
    ----------
    values : ndarray
        Values to split in two classes.
    n_bins : int, optional
        Number of histogram bins.

    Returns
    -------
    float
        Threshold (a bin edge); values above it form the bright class.
    """
    counts, edges = np.histogram(values, bins=n_bins)
    centers = (edges[:-1] + edges[1:]) / 2
    weight_low = np.cumsum(counts)[:-1]
    weight_high = counts.sum() - weight_low
    sum_low = np.cumsum(counts * centers)[:-1]
    mean_low = sum_low / np.maximum(weight_low, 1)
    mean_high = (np.sum(counts * centers) - sum_low) / np.maximum(weight_high, 1)
    between = weight_low * weight_high * (mean_low - mean_high) ** 2
    return float(edges[1:-1][np.argmax(between)])


def tile_rows(image: np.ndarray) -> tuple[int, int]:
    """
    First and past-the-last rows of the spectralon tile: the first run of consecutive rows whose
    mean exceeds TILE_FACTOR times the median of the image.

    Parameters
    ----------
    image : ndarray
        Band-mean image of shape (lines, samples).

    Returns
    -------
    tuple of int
        (start, stop) row indices of the tile.

    Raises
    ------
    ValueError
        If no row is bright enough.
    """
    bright = image.mean(axis=1) > TILE_FACTOR * np.median(image)
    if not bright.any():
        raise ValueError("no spectralon tile found")
    start = int(np.argmax(bright))
    stop = start + int(np.argmin(bright[start:])) if not bright[start:].all() else len(bright)
    return start, stop


def segment_kernels(cube: np.ndarray) -> np.ndarray:
    """
    Label the 48 kernels of a cube, numbered 1..48 in reading order of the 8 x 6 grid.

    Parameters
    ----------
    cube : ndarray
        Cube of shape (lines, bands, samples).

    Returns
    -------
    ndarray
        int32 label image of shape (lines, samples): 0 background, k in 1..48 kernel k
        (grid row (k - 1) // 6, column (k - 1) % 6).

    Raises
    ------
    ValueError
        If no tile is found, the number of kernels is not 48, or the kernels do not form
        8 rows of 6.
    """
    image = cube.mean(axis=1, dtype=np.float64)
    area_rows = slice(0, tile_rows(image)[0] - TILE_MARGIN)
    area_cols = slice(EDGE_COLUMNS, image.shape[1] - EDGE_COLUMNS)
    area = image[area_rows, area_cols]
    labels, n_components = ndimage.label(area > otsu_threshold(area))
    sizes = np.bincount(labels.ravel(), minlength=n_components + 1)
    extents = np.array([[0, 0]] + [[s[0].stop - s[0].start, s[1].stop - s[1].start]
                                   for s in ndimage.find_objects(labels)])
    keep = np.flatnonzero((sizes >= MIN_PIXELS) & (extents.max(axis=1) <= MAX_EXTENT))
    keep = keep[keep > 0]
    if len(keep) != N_KERNELS:
        raise ValueError(f"expected {N_KERNELS} kernels, found {len(keep)} components of "
                         f">= {MIN_PIXELS} pixels and extent <= {MAX_EXTENT}")
    compact = np.zeros(n_components + 1, dtype=np.int32)
    compact[keep] = np.arange(1, N_KERNELS + 1)
    labels = compact[labels]

    centroids = np.array(ndimage.center_of_mass(area, labels, np.arange(1, N_KERNELS + 1)))
    by_row = np.argsort(centroids[:, 0]).reshape(GRID_ROWS, GRID_COLS)
    row_y = centroids[by_row, 0]
    if np.any(row_y[1:].min(axis=1) <= row_y[:-1].max(axis=1)):
        raise ValueError("kernel centroids do not form 8 separated rows of 6")
    order = np.take_along_axis(by_row, np.argsort(centroids[by_row, 1], axis=1), axis=1).ravel()
    relabel = np.zeros(N_KERNELS + 1, dtype=np.int32)
    relabel[order + 1] = np.arange(1, N_KERNELS + 1)
    full = np.zeros((cube.shape[0], cube.shape[2]), dtype=np.int32)
    full[area_rows, area_cols] = relabel[labels]
    return full


def read_index(root: str | Path, species: list[str]) -> list[dict]:
    """
    Rows of index.csv for the given species, in file order.

    Parameters
    ----------
    root : str or Path
        Folder data/rice_seeds.
    species : list of str
        Species full names (column 'Species Full Name').

    Returns
    -------
    list of dict
        One row per cube: 'Species Full Name', 'Species Short Name', 'Bundle Number', 'Folder',
        'File Name'.
    """
    with open(Path(root) / "index.csv", newline="", encoding="utf-8") as f:
        return [row for row in csv.DictReader(f) if row["Species Full Name"] in species]


def load_descriptors(root: str | Path, species: list[str], bin_width: int = 2, ddof: int = 0,
                     calibrate: bool = False, drop_bands: tuple[int, int] | None = None) -> dict:
    """
    Gaussian descriptor (sample mean and covariance of its pixels) of every kernel.

    The bands of drop_bands are removed, then the kept bands are averaged in consecutive groups
    of bin_width, giving p = n_kept / bin_width features per pixel.

    Parameters
    ----------
    root : str or Path
        Folder data/rice_seeds.
    species : list of str
        Species full names; label k is the position in this list.
    bin_width : int, optional
        Number of adjacent bands averaged together (default 2). Must divide N_BANDS and both
        ends of drop_bands, so that no group straddles the removed range.
    ddof : {0, 1}, optional
        Covariance denominator n_pixels - ddof (default 0: 1/n).
    calibrate : bool, optional
        Convert counts to reflectance (x - dark) / (white - dark) per band and sample, see the
        module docstring (default False: raw counts). Needs <Folder>/black.hdr/.raw.
    drop_bands : tuple of int, optional
        Half-open range [start, stop) of bands removed (default None: keep all 256 bands);
        SATURATED_BANDS when calibrating cubes whose tile saturates.

    Returns
    -------
    dict
        'stems' (n,) str '<File Name>-k<kk>', 'labels' (n,) int64, 'bundles' (n,) int64,
        'folders' (n,) str, 'kernel' (n,) int64 in 1..48, 'n_pixels' (n,) int64,
        'means' (n, p), 'covariances' (n, p, p) SPD (checked by estimate_descriptors), in
        index.csv then grid order; 'excluded_short' lists the stems of the kernels with fewer
        than 2p pixels, which get no descriptor; 'bands' (n_kept,) int64 kept band indices.

    Raises
    ------
    ValueError
        If bin_width does not divide N_BANDS or the ends of drop_bands, a species has no cube, a
        segmentation fails, a kept band of a tile is saturated or not brighter than the dark
        reference when calibrating, or a covariance is not SPD.
    """
    if N_BANDS % bin_width or (drop_bands and (drop_bands[0] % bin_width or drop_bands[1] % bin_width)):
        raise ValueError(f"bin_width {bin_width} must divide {N_BANDS} and the ends of {drop_bands}")
    bands = np.setdiff1d(np.arange(N_BANDS), np.arange(*drop_bands) if drop_bands else [])
    p = len(bands) // bin_width
    rows = read_index(root, species)
    missing = set(species) - {row["Species Full Name"] for row in rows}
    if missing:
        raise ValueError(f"species without cube in index.csv: {sorted(missing)}")
    out = {k: [] for k in ("stems", "labels", "bundles", "folders", "kernel", "n_pixels",
                           "means", "covariances", "excluded_short")}
    darks = {}
    for row in rows:
        cube = read_cube(Path(root) / row["Folder"] / f"{row['File Name']}.hdr")
        labels = segment_kernels(cube)
        if calibrate:
            if row["Folder"] not in darks:
                black = read_cube(Path(root) / row["Folder"] / "black.hdr")
                darks[row["Folder"]] = black[:, bands].mean(axis=0, dtype=np.float64)
            dark = darks[row["Folder"]]                                    # (n_kept, samples)
            start, stop = tile_rows(cube.mean(axis=1, dtype=np.float64))
            tile = cube[start + TILE_EDGE:stop - TILE_EDGE][:, bands]       # (rows, n_kept, samples)
            if len(tile) == 0 or tile.max() >= SATURATION:
                raise ValueError(f"{row['File Name']}: tile interior empty or saturated in kept bands")
            span = tile.mean(axis=0, dtype=np.float64) - dark
            if span.min() <= 0:
                raise ValueError(f"{row['File Name']}: tile not brighter than the dark reference")
        for kernel in range(1, N_KERNELS + 1):
            line_idx, sample_idx = np.nonzero(labels == kernel)
            stem = f"{row['File Name']}-k{kernel:02d}"
            if len(line_idx) < 2 * p:
                out["excluded_short"].append(stem)
                continue
            X = cube[line_idx, :, sample_idx][:, bands].astype(np.float64)  # (n_pixels, n_kept)
            if calibrate:
                X = (X - dark[:, sample_idx].T) / span[:, sample_idx].T
            X = X.reshape(len(X), p, bin_width).mean(axis=2)
            mu, Sigma = estimate_descriptors(X[None], ddof=ddof)
            out["stems"].append(stem)
            out["labels"].append(species.index(row["Species Full Name"]))
            out["bundles"].append(int(row["Bundle Number"]))
            out["folders"].append(row["Folder"])
            out["kernel"].append(kernel)
            out["n_pixels"].append(len(X))
            out["means"].append(mu[0])
            out["covariances"].append(Sigma[0])
    return dict(stems=np.array(out["stems"]), labels=np.array(out["labels"], dtype=np.int64),
                bundles=np.array(out["bundles"], dtype=np.int64), folders=np.array(out["folders"]),
                kernel=np.array(out["kernel"], dtype=np.int64),
                n_pixels=np.array(out["n_pixels"], dtype=np.int64),
                means=np.array(out["means"]), covariances=np.array(out["covariances"]),
                excluded_short=out["excluded_short"], bands=bands)
