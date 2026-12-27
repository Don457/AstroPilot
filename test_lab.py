import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from pilot.data import SOURCES, prepare
from pilot.replay import BH, K2, REFERENCE, play, campaigns, mass_function, planet_fit
from pilot.plan import rank
from pilot.photometry import control_tables, search
from pilot.validation import external_check
from astropilot import fit, velocities


class Math(unittest.TestCase):
    def test_units(self):
        self.assertAlmostEqual(
            mass_function([1, 0, 0, 0, 1, 0]), 1.03615e-7, delta=1e-11
        )

    def test_phase_degeneracy(self):
        with self.assertRaises(ValueError):
            planet_fit(np.ones((8, 3)), REFERENCE, 0)


folder = Path("data")


@unittest.skipUnless(
    all((folder / k).exists() for k in SOURCES if "_subset" not in k), "fetch inputs"
)
class Archives(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare(folder, True, False)
        cls.data = campaigns(folder)
        cls.initial = fit(cls.data[BH][0])

    def run_policy(self, data, budget=3, policy="gain", costs=None):
        return play(
            data,
            REFERENCE,
            budget,
            policy,
            costs or {BH: 1, K2: 1},
            initial=self.initial,
        )

    def test_holdout_isolation(self):
        import copy

        other = copy.deepcopy(self.data)
        for _, _, v in other.values():
            v[:, 1] += 100
        a = self.run_policy(self.data)
        b = self.run_policy(other)
        self.assertEqual(a["actions"], b["actions"])
        self.assertNotEqual(a["scores"], b["scores"])

    def test_no_peeking(self):
        import copy

        other = copy.deepcopy(self.data)
        for _, blocks, _ in other.values():
            for b in blocks:
                b[:, 1:] += 30
        a, b = [self.run_policy(x)["actions"][0] for x in (self.data, other)]
        self.assertEqual(a["options"], b["options"])
        self.assertEqual(a["chosen"], b["chosen"])
        self.assertNotEqual(a["after"], b["after"])

    def test_costs(self):
        for p in ("gain", "fixed", "rotate"):
            r = self.run_policy(self.data, 2, p, {BH: 3, K2: 1})
            self.assertEqual([a["chosen"]["target"] for a in r["actions"]], [K2, K2])
            self.assertEqual(r["remaining"], 0)
        self.assertEqual(self.run_policy(self.data, 0)["actions"], [])

    def test_full_orbit(self):
        fit_all = fit(velocities(folder / "all_data.csv"))[0]
        self.assertAlmostEqual(fit_all[0], 185.3947, delta=0.001)
        self.assertAlmostEqual(mass_function(fit_all), 3.92416, delta=0.001)
        self.assertEqual(
            set(external_check(folder / "all_data.csv", fit_all)),
            {"ESPRESSO", "HIRES", "TRES"},
        )

    def test_grid(self):
        targets = [search(folder / f) for f in sorted(SOURCES) if f.endswith(".fits")]
        self.assertEqual(
            [x["mode"] for x in targets], ["blind_grid"] * 3 + ["directed"]
        )
        for x, p in zip(targets, [3.551, 2.205, 2.471, 0.3693]):
            self.assertAlmostEqual(x["period_d"], p, delta=0.004)

    def test_plan(self):
        rows = pd.read_csv("windows.example.csv")
        history = {k: v[0] for k, v in self.data.items()}
        self.assertFalse(any(r["allowed"] for r in rank(history, rows, 1)))
        best = rank(history, rows, 20)[0]
        self.assertTrue(best["allowed"])
        self.assertEqual(best["cost"], 20)
        with self.assertRaises(ValueError):
            rank(history, rows.assign(observed=1), 20)
        for col, val in [
            ("cost", 0),
            ("scale", "MJD"),
            ("jd", 1),
            ("forecast_sigma", float("nan")),
        ]:
            bad = rows.iloc[:1].copy()
            bad[col] = val
            with self.assertRaises(ValueError):
                rank(history, bad, 20)


@unittest.skipUnless(
    all((folder / k).exists() for k in SOURCES if "_subset" in k), "fetch LEO controls"
)
class Controls(unittest.TestCase):
    def test_monotone(self):
        a = control_tables(folder, 8)
        b = control_tables(folder, 15)
        for k in a:
            self.assertLessEqual(b[k]["retained"], a[k]["retained"])
            self.assertEqual(sum(r[1] for r in a[k]["by_period"]), a[k]["retained"])
