import tempfile
import unittest
from pathlib import Path

import pandas as pd

from pilot.data import digest
from pilot.export import export
from pilot.replay import campaigns, K2


class Bridge(unittest.TestCase):
    @unittest.skipUnless(Path("data/k2-131.txt").exists(), "run pilot first")
    def test_split(self):
        with tempfile.TemporaryDirectory(dir=".") as folder:
            root = Path(folder)
            source = Path("data")
            meta = export(source, root)
            for name, info in meta["files"].items():
                self.assertEqual(digest(root / name), info["sha256"])
            parts = [
                pd.read_csv(root / f"harpsn_{label}.csv")
                for label in ("train", "round1", "round2", "round3", "holdout")
            ]
            self.assertEqual(list(map(len, parts)), [13, 8, 5, 6, 7])
            self.assertTrue((pd.concat(parts).day.diff().dropna() > 0).all())
            rv = campaigns(source)[K2][0][0, 1]
            self.assertAlmostEqual(parts[0].rv_kms.iloc[0] * 1000, rv)
