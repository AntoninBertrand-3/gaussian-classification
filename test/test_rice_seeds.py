import tempfile
import unittest
from pathlib import Path

import numpy as np

from gaussian_classification.rice_seeds import (N_BANDS, SATURATION, TILE_EDGE, load_descriptors,
                                                otsu_threshold, read_cube, segment_kernels,
                                                tile_rows)

LINES, SAMPLES = 230, 130
TILE = slice(185, 215)                # spectralon tile rows
KERNEL_ROWS, KERNEL_COLS = 10, 12     # 120 pixels per synthetic kernel


def kernel_box(k: int) -> tuple[slice, slice]:
    """
    Rows and columns of synthetic kernel k (1..48) of the 8 x 6 grid.

    Parameters
    ----------
    k : int
        Kernel number in reading order.

    Returns
    -------
    tuple of slice
        Line and sample slices of the kernel rectangle.
    """
    row, col = divmod(k - 1, 6)
    top, left = 5 + 20 * row, 14 + 18 * col
    return slice(top, top + KERNEL_ROWS), slice(left, left + KERNEL_COLS)


def write_cube(folder: Path, stem: str, rng: np.random.Generator) -> np.ndarray:
    """
    Write a synthetic ENVI cube: 48 bright kernels, a bright left edge, a fragment, a thin
    vertical line, a label-like strip, a tile.

    Parameters
    ----------
    folder : Path
        Destination folder.
    stem : str
        File stem of the .hdr/.raw pair.
    rng : Generator
        Random generator of the pixel noise.

    Returns
    -------
    ndarray
        The cube, uint16 of shape (LINES, N_BANDS, SAMPLES).
    """
    cube = rng.integers(290, 340, size=(LINES, N_BANDS, SAMPLES)).astype(np.uint16)
    for k in range(1, 49):
        rows, cols = kernel_box(k)
        cube[rows, :, cols] = rng.integers(900, 1300, size=(KERNEL_ROWS, N_BANDS, KERNEL_COLS))
    cube[:, :, :4] = 1500                 # bright paper edge, inside the cropped columns
    cube[172:174, :, 60:62] = 1200        # 4-pixel fragment, under the minimum size
    cube[5:120, :, 9:11] = 1200           # thin vertical line, 115 x 2 > MAX_EXTENT rows
    cube[20:140, :, 119:122] = 1500       # label-like strip at the right, 120 x 3
    cube[TILE] = 2500 + 5 * np.arange(SAMPLES)    # spectralon tile, varying across columns
    folder.mkdir(parents=True, exist_ok=True)
    cube.astype("<u2").tofile(folder / f"{stem}.raw")
    (folder / f"{stem}.hdr").write_text(
        f"ENVI\nsamples = {SAMPLES}\nlines = {LINES}\nbands = {N_BANDS}\nheader offset = 0\n"
        "file type = ENVI Standard\ndata type = 12\ninterleave = bil\nbyte order = 0\n"
        "Wavelength = { 1.0,\n2.0 }\n")
    return cube


def write_black(folder: Path, rng: np.random.Generator) -> np.ndarray:
    """
    Write a synthetic dark reference black.hdr/.raw of 20 lines.

    Parameters
    ----------
    folder : Path
        Destination folder (must exist).
    rng : Generator
        Random generator of the dark counts.

    Returns
    -------
    ndarray
        The dark cube, uint16 of shape (20, N_BANDS, SAMPLES).
    """
    black = rng.integers(200, 220, size=(20, N_BANDS, SAMPLES)).astype(np.uint16)
    black.astype("<u2").tofile(folder / "black.raw")
    (folder / "black.hdr").write_text(
        f"ENVI\nsamples = {SAMPLES}\nlines = 20\nbands = {N_BANDS}\nheader offset = 0\n"
        "data type = 12\ninterleave = bil\nbyte order = 0\n")
    return black


class TestRiceSeeds(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        rng = np.random.default_rng(0)
        self.cubes = {"A-01": write_cube(self.root / "batch1", "A-01", rng),
                      "B-01": write_cube(self.root / "batch1", "B-01", rng)}
        (self.root / "index.csv").write_text(
            "Species Full Name,Species Short Name,Bundle Number,Folder,File Name\n"
            "SpeciesA,A,1,batch1,A-01\nSpeciesB,B,1,batch1,B-01\nSpeciesC,C,1,batch1,C-01\n")
        self.black = write_black(self.root / "batch1", rng)

    def tearDown(self):
        self.tmp.cleanup()

    def test_read_cube(self):
        cube = read_cube(self.root / "batch1" / "A-01.hdr")
        self.assertEqual(cube.shape, (LINES, N_BANDS, SAMPLES))
        np.testing.assert_array_equal(cube, self.cubes["A-01"])

    def test_read_cube_rejects_other_layout(self):
        hdr = self.root / "batch1" / "A-01.hdr"
        hdr.write_text(hdr.read_text().replace("interleave = bil", "interleave = bsq"))
        with self.assertRaises(ValueError):
            read_cube(hdr)

    def test_otsu_splits_two_modes(self):
        values = np.concatenate([np.full(1000, 300.0), np.full(200, 1000.0)])
        self.assertTrue(300 <= otsu_threshold(values) < 1000)

    def test_segmentation_grid_order(self):
        labels = segment_kernels(read_cube(self.root / "batch1" / "A-01.hdr"))
        self.assertEqual(labels.max(), 48)
        for k in (1, 6, 7, 48):
            rows, cols = kernel_box(k)
            expected = np.zeros((LINES, SAMPLES), dtype=bool)
            expected[rows, cols] = True
            np.testing.assert_array_equal(labels == k, expected)

    def test_descriptors_with_band_binning(self):
        d = load_descriptors(self.root, ["SpeciesB", "SpeciesA"], bin_width=128)
        self.assertEqual(len(d["stems"]), 96)
        self.assertEqual(d["stems"][0], "A-01-k01")
        self.assertEqual(d["labels"][0], 1)
        self.assertEqual(d["labels"][48], 0)
        self.assertTrue(np.all(d["n_pixels"] == KERNEL_ROWS * KERNEL_COLS))
        rows, cols = kernel_box(7)
        X = self.cubes["A-01"][rows, :, cols].astype(float)              # (10, 256, 12)
        X = X.transpose(0, 2, 1).reshape(-1, N_BANDS).reshape(-1, 2, 128).mean(axis=2)
        np.testing.assert_allclose(d["means"][6], X.mean(axis=0))
        np.testing.assert_allclose(d["covariances"][6], np.cov(X.T, bias=True), rtol=1e-10)
        self.assertEqual(d["excluded_short"], [])

    def test_kernels_under_2p_pixels_are_excluded(self):
        d = load_descriptors(self.root, ["SpeciesA"], bin_width=1)      # 2p = 512 > 120 pixels
        self.assertEqual(len(d["stems"]), 0)
        self.assertEqual(len(d["excluded_short"]), 48)

    def test_tile_rows(self):
        image = self.cubes["A-01"].mean(axis=1, dtype=np.float64)
        self.assertEqual(tile_rows(image), (TILE.start, TILE.stop))

    def test_calibrated_descriptors(self):
        d = load_descriptors(self.root, ["SpeciesA"], bin_width=4, calibrate=True, drop_bands=(100, 140))
        bands = np.r_[0:100, 140:N_BANDS]                 # p = 54, 2p = 108 < 120 pixels
        np.testing.assert_array_equal(d["bands"], bands)
        self.assertEqual(d["means"].shape, (48, len(bands) // 4))
        rows, cols = kernel_box(7)
        cube = self.cubes["A-01"].astype(float)
        dark = self.black.mean(axis=0)[bands][:, cols]                             # (n_kept, 12)
        white = cube[TILE.start + TILE_EDGE:TILE.stop - TILE_EDGE].mean(axis=0)[bands][:, cols]
        R = (cube[rows][:, bands][:, :, cols] - dark) / (white - dark)               # (10, n_kept, 12)
        X = R.transpose(0, 2, 1).reshape(-1, len(bands) // 4, 4).mean(axis=2)
        np.testing.assert_allclose(d["means"][6], X.mean(axis=0), rtol=1e-12)
        np.testing.assert_allclose(d["covariances"][6], np.cov(X.T, bias=True), rtol=1e-9)

    def test_calibration_rejects_saturated_tile(self):
        cube = self.cubes["A-01"].copy()
        cube[TILE.start + TILE_EDGE, 120, 50] = SATURATION
        cube.astype("<u2").tofile(self.root / "batch1" / "A-01.raw")
        with self.assertRaises(ValueError):
            load_descriptors(self.root, ["SpeciesA"], calibrate=True)
        d = load_descriptors(self.root, ["SpeciesA"], bin_width=8, calibrate=True, drop_bands=(120, 128))
        self.assertEqual(len(d["stems"]), 48)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            load_descriptors(self.root, ["SpeciesA"], bin_width=2, drop_bands=(89, 134))
        with self.assertRaises(ValueError):
            load_descriptors(self.root, ["SpeciesA"], bin_width=3)
        with self.assertRaises(ValueError):
            load_descriptors(self.root, ["SpeciesZ"])


if __name__ == "__main__":
    unittest.main()
