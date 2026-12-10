import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

from gaussian_classification.hyperleaf import N_BANDS, SATURATION, load_descriptors

HEADER = "ImageId,GrainWeight,Gsw,PhiPS2,Fertilizer,Heerup,Kvium,Rembrandt,Sheriff\n"


class TestLoadDescriptors(unittest.TestCase):
    def setUp(self) -> None:
        """
        Write three synthetic leaves: Heerup (one saturated pixel), Kvium, Rembrandt (too few
        pixels once saturated pixels are removed).

        Returns
        -------
        None
        """
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "images").mkdir()
        rng = np.random.default_rng(0)
        self.cubes = {}
        for image_id, n_rows, n_sat in (("00001", 20, 1), ("00002", 20, 0), ("00003", 3, 30)):
            cube = np.zeros((N_BANDS, 48, 352), dtype=np.uint16)
            cube[:, 10:10 + n_rows, 50:80] = rng.integers(100, 5000, size=(N_BANDS, n_rows, 30))
            cube[7, 10, 50:50 + n_sat] = SATURATION
            tifffile.imwrite(self.root / "images" / f"{image_id}.tiff", cube)
            self.cubes[image_id] = cube
        (self.root / "train.csv").write_text(
            HEADER + "00001,1,0,0,0.5,1,0,0,0\n00002,1,0,0,0.0,0,1,0,0\n00003,1,0,0,1.0,0,0,1,0\n",
            encoding="utf-8")

    def tearDown(self) -> None:
        """
        Remove the temporary folder.

        Returns
        -------
        None
        """
        self.tmp.cleanup()

    def test_descriptors(self) -> None:
        """
        Labels follow the cultivar list, saturated pixels are dropped, the descriptor equals the
        binned sample mean and 1/n covariance, short leaves are excluded.

        Returns
        -------
        None
        """
        data = load_descriptors(self.root, ["Rembrandt", "Heerup"], bin_width=4)
        self.assertEqual(data["ids"].tolist(), ["00001"])
        self.assertEqual(data["labels"].tolist(), [1])
        self.assertEqual(data["excluded_short"], ["00003"])
        self.assertEqual(data["n_leaf"].tolist(), [600])
        self.assertEqual(data["n_pixels"].tolist(), [599])
        X = self.cubes["00001"][:, 10:30, 50:80].reshape(N_BANDS, -1).T.astype(float)
        X = X[(X < SATURATION).all(axis=1)].reshape(-1, N_BANDS // 4, 4).mean(axis=2)
        np.testing.assert_allclose(data["means"][0], X.mean(axis=0))
        np.testing.assert_allclose(data["covariances"][0], np.cov(X.T, bias=True), rtol=1e-10)

    def test_keep_saturated(self) -> None:
        """
        With drop_saturated=False every leaf pixel is used.

        Returns
        -------
        None
        """
        data = load_descriptors(self.root, ["Heerup"], bin_width=4, drop_saturated=False)
        self.assertEqual(data["n_pixels"].tolist(), [600])

    def test_errors(self) -> None:
        """
        Unknown cultivar and a bin width not dividing 204 are refused.

        Returns
        -------
        None
        """
        with self.assertRaises(ValueError):
            load_descriptors(self.root, ["Unknown"])
        with self.assertRaises(ValueError):
            load_descriptors(self.root, ["Heerup"], bin_width=5)


if __name__ == "__main__":
    unittest.main()
