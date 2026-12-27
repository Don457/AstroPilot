import tempfile
import unittest
from pathlib import Path
import numpy as np
import astropilot as ap


class PilotTests(unittest.TestCase):
    def test_integrity(self):
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            path = Path(tmp)
            (path/ap.SOURCES[0][0].split("/")[-1]).write_bytes(b"corrupted")
            with self.assertRaises(ValueError):
                ap.get_data(path, True)

    def test_circular(self):
        t = np.array([2459800., 2459850., 2459900.])
        np.testing.assert_allclose(ap.orbit(t,[200,0,0,0,20,10]), [30,10,-10])

    def test_budget_guard(self):
        with self.assertRaises(ValueError):
            ap.replay([], [], "adaptive", 1)


@unittest.skipUnless(all((Path("data")/u.split("/")[-1]).exists() for u,_ in ap.SOURCES),
                     "Run astropilot.py first for archive tests")
class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        light, rv = ap.get_data(Path("data"), True)
        cls.rv = ap.velocities(rv)
        cls.light = light

    def test_period(self):
        result, _ = ap.transit(self.light)
        self.assertAlmostEqual(result["period_days"], 2.205, delta=.01)

    def test_selection_and_no_future_velocity(self):
        past = self.rv[:35]
        blocks = np.split(self.rv[35:50].copy(), 3)
        _, a = ap.replay(past, blocks, "adaptive", 3)
        self.assertEqual(len(a), 3)
        for action in a:
            self.assertEqual(action["sigma_model"], max(action["options_sigma"]))
        for block in blocks:
            block[block[:,0] != a[0]["hjd"],1] += 20
        _, b = ap.replay(past, blocks, "adaptive", 2)
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[1]["hjd"], b[1]["hjd"])

    def test_zero(self):
        _, actions = ap.replay(self.rv[:35], [], "first", 0)
        self.assertEqual(actions, [])
