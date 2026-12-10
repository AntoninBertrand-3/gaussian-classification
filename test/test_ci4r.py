import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from gaussian_classification.ci4r import JET, jet_to_values, load_descriptors


def render(values: np.ndarray) -> np.ndarray:
    """
    Render values in [0, 1] with the 256-entry jet table, as the dataset images are.

    Parameters
    ----------
    values : ndarray
        Values, shape (H, W).

    Returns
    -------
    ndarray
        RGB image, shape (H, W, 3), uint8.
    """
    return np.round(JET[np.round(values * 255).astype(int)]).astype(np.uint8)


class TestJet(unittest.TestCase):
    def test_round_trip(self) -> None:
        """
        Inverting a jet rendering recovers the quantized values exactly, except for the entries
        28-32 that share one uint8 colour (error at most 2/255).

        Returns
        -------
        None
        """
        values = np.arange(256).reshape(16, 16) / 255
        recovered, max_distance = jet_to_values(render(values))
        error = np.abs(recovered - values).ravel()
        self.assertLessEqual(set(np.flatnonzero(error > 1e-12).tolist()), {28, 29, 30, 31, 32})
        self.assertLessEqual(error.max(), 2 / 255 + 1e-12)
        self.assertLess(max_distance, 1.0)


class TestLoadDescriptors(unittest.TestCase):
    def setUp(self) -> None:
        """
        Write three spectrograms: Away (participant 10), a copy of it, Kneel (participant 00,
        merged into 14), and a Bend image with a constant Doppler bin.

        Returns
        -------
        None
        """
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        folder = self.root / "11_class_activity_data" / "77GHz"
        rng = np.random.default_rng(0)
        self.values = {}
        for cls, name, constant in (("Away", "04060010_1_Raw_0.png", False),
                                    ("Kneel", "04060000_2_Raw_0.png", False),
                                    ("Bend", "04060010_3_Raw_0.png", True)):
            (folder / cls).mkdir(parents=True)
            values = np.round(rng.uniform(size=(40, 50)) * 255) / 255
            if constant:
                values[:] = 0.5
            Image.fromarray(render(values)).save(folder / cls / name)
            self.values[cls] = values
        (folder / "Away" / "04060010_1_Raw_0 (copy).png").write_bytes(
            (folder / "Away" / "04060010_1_Raw_0.png").read_bytes())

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
        Duplicates and constant-bin recordings are dropped; the descriptor is the 1/T mean and
        covariance of the band-averaged, Doppler-flipped columns; participants follow the name.

        Returns
        -------
        None
        """
        data = load_descriptors(self.root, band=0.5, p=4)
        self.assertEqual(data["files"].tolist(), ["Away/04060010_1_Raw_0.png", "Kneel/04060000_2_Raw_0.png"])
        self.assertEqual(data["labels"].tolist(), [0, 3])
        self.assertEqual(data["participants"].tolist(), ["10", "14"])
        self.assertEqual(data["duplicates"], ["Away/04060010_1_Raw_0 (copy).png"])
        self.assertEqual(data["constant_bin"], ["Bend/04060010_3_Raw_0.png"])
        values, _ = jet_to_values(render(self.values["Away"]))
        X = values[::-1][10:30].reshape(4, 5, 50).mean(axis=1).T              # (T, p)
        np.testing.assert_allclose(data["means"][0], X.mean(axis=0))
        np.testing.assert_allclose(data["covariances"][0], np.cov(X.T, bias=True), rtol=1e-10)
        self.assertEqual(data["n_time"].tolist(), [50, 50])

    def test_errors(self) -> None:
        """
        Too narrow a band, too short a recording and a missing sensor raise.

        Returns
        -------
        None
        """
        with self.assertRaises(ValueError):
            load_descriptors(self.root, band=0.05, p=4)
        with self.assertRaises(ValueError):
            load_descriptors(self.root, band=1.0, p=30)
        with self.assertRaises(FileNotFoundError):
            load_descriptors(self.root, sensor="Xethru")


if __name__ == "__main__":
    unittest.main()
