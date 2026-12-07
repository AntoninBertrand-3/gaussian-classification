import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

from gaussian_classification.wheat_disease import N_FEATURES, load_descriptors, read_patch


class TestWheatDisease(unittest.TestCase):
    def setUp(self):
        # Synthetic train/HS folder: 125- and 126-band patches, an all-zero patch, a patch with
        # too few valid pixels, and a patch with some zero pixels.
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        folder = self.root / "train" / "HS"
        folder.mkdir(parents=True)
        rng = np.random.default_rng(0)
        self.patches = {}
        for stem, bands in [("Health_hyper_1", 125), ("Rust_hyper_2", 126), ("Other_hyper_3", 125)]:
            patch = rng.integers(1, 60000, size=(32, 32, bands), dtype=np.uint16)
            if stem == "Other_hyper_3":
                patch[:4] = 0           # 128 zero pixels: 896 valid
            tifffile.imwrite(folder / f"{stem}.tif", patch)
            self.patches[stem] = patch
        tifffile.imwrite(folder / "Health_hyper_4.tif", np.zeros((32, 32, 125), dtype=np.uint16))
        short = np.zeros((32, 32, 125), dtype=np.uint16)
        short[0, :10] = 7               # 10 valid pixels < 2 p
        tifffile.imwrite(folder / "Other_hyper_5.tif", short)

    def tearDown(self):
        self.tmp.cleanup()

    def test_band_window(self):
        X = read_patch(self.root / "train" / "HS" / "Rust_hyper_2.tif")
        self.assertEqual(X.shape, (1024, N_FEATURES))
        np.testing.assert_array_equal(X, self.patches["Rust_hyper_2"][..., 8:115].reshape(-1, 107))

    def test_descriptors_and_exclusions(self):
        d = load_descriptors(self.root, ddof=0)
        self.assertEqual(d["stems"].tolist(), ["Health_hyper_1", "Other_hyper_3", "Rust_hyper_2"])
        self.assertEqual(d["labels"].tolist(), [0, 1, 2])
        self.assertEqual(d["n_valid"].tolist(), [1024, 896, 1024])
        self.assertEqual(d["excluded_zero"], ["Health_hyper_4"])
        self.assertEqual(d["excluded_short"], ["Other_hyper_5"])
        X = self.patches["Other_hyper_3"][4:, :, 8:115].reshape(-1, 107).astype(float)
        np.testing.assert_allclose(d["means"][1], X.mean(axis=0))
        np.testing.assert_allclose(d["covariances"][1], np.cov(X.T, bias=True), rtol=1e-10)

    def test_unknown_part(self):
        with self.assertRaises(ValueError):
            load_descriptors(self.root, part="test")


if __name__ == "__main__":
    unittest.main()
