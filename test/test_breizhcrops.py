import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from gaussian_classification.breizhcrops import (
    DATE_COLUMN, N_BANDS, load_series, read_index, sample_dates)


def write_fake_region(root: Path) -> dict[str, np.ndarray]:
    """
    Write a tiny BreizhCrops-like region 'fake' (class mapping, index, H5) under root.

    Parameters
    ----------
    root : Path
        Temporary data root.

    Returns
    -------
    arrays : dict of ndarray
        The raw series written, keyed by H5 path, each of shape (T, 17).
    """
    (root / "2017" / "L1C").mkdir(parents=True)
    (root / "classmapping.csv").write_text(
        ",id,classname,code\n1,0,barley,ORH\n2,8,temporary meadows,PTR\n", encoding="utf-8")
    rng = np.random.default_rng(1)
    lengths = {"csv/fake/1.csv": 60, "csv/fake/2.csv": 30, "csv/fake/3.csv": 50, "csv/fake/4.csv": 0}
    codes = {"csv/fake/1.csv": "ORH", "csv/fake/2.csv": "PTR", "csv/fake/3.csv": "XXX",
             "csv/fake/4.csv": "PTR"}
    arrays = {}
    with h5py.File(root / "2017" / "L1C" / "fake.h5", "w") as f:
        for path, T in lengths.items():
            X = rng.uniform(0, 1e4, size=(T, 17))
            X[:, DATE_COLUMN] = np.sort(rng.uniform(1.48e18, 1.51e18, size=T))
            f[path] = X
            arrays[path] = X
    lines = ["﻿,id,CODE_CULTU,path,idx,meanQA60,sequencelength"]
    for k, (path, T) in enumerate(lengths.items()):
        lines.append(f"{k},{k + 1},{codes[path]},{path},{k},12.5,{T}")
    (root / "2017" / "L1C" / "fake.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return arrays


class TestBreizhCrops(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.arrays = write_fake_region(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_read_index_filters_unmapped_and_empty(self):
        index = read_index(self.root, "fake")
        np.testing.assert_array_equal(index["id"], [1, 2])
        np.testing.assert_array_equal(index["label"], [0, 8])
        np.testing.assert_array_equal(index["length"], [60, 30])
        self.assertEqual(list(index["path"]), ["csv/fake/1.csv", "csv/fake/2.csv"])

    def test_load_series_returns_raw_arrays(self):
        index = read_index(self.root, "fake")
        series = load_series(self.root / "2017" / "L1C" / "fake.h5", index["path"])
        for path, X in zip(index["path"], series):
            np.testing.assert_array_equal(X, self.arrays[path])

    def test_sample_dates(self):
        index = read_index(self.root, "fake")
        series = load_series(self.root / "2017" / "L1C" / "fake.h5", index["path"])
        batches = sample_dates(series, 45, np.random.default_rng(0))
        self.assertEqual(batches.shape, (2, 45, N_BANDS))
        for X, B in zip(series, batches):
            # every drawn row is a scaled row of the series, in increasing date order
            rows = X[:, :N_BANDS] * 1e-4
            idx = [int(np.flatnonzero(np.all(rows == b, axis=1))[0]) for b in B]
            self.assertTrue(np.all(np.diff(idx) >= 0))
        # the 60-date series is drawn without replacement, the 30-date one with replacement
        self.assertEqual(len(np.unique(batches[0], axis=0)), 45)
        self.assertLess(len(np.unique(batches[1], axis=0)), 45)
        # seeded draws are reproducible
        again = sample_dates(series, 45, np.random.default_rng(0))
        np.testing.assert_array_equal(batches, again)


if __name__ == "__main__":
    unittest.main()
