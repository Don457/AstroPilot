"""Rank user-supplied feasible windows, without access to future observations."""

import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from astropilot import fit
from .data import prepare, digest
from .replay import BH, K2, REFERENCE, planet_fit, measure, campaigns

FIELDS = ["target", "jd", "scale", "cost", "forecast_sigma"]


def rank(history, windows, budget, jitter=15.0):
    if not np.isfinite(budget) or budget <= 0 or not np.isfinite(jitter) or jitter < 0:
        raise ValueError("Positive budget and nonnegative jitter required")
    if windows.empty or set(windows.columns) != set(FIELDS):
        raise ValueError("Supply only " + ", ".join(FIELDS))
    if windows.duplicated(["target", "jd"]).any():
        raise ValueError("Duplicate target and epoch")
    states = {}
    rows = []
    for rec in windows.itertuples(index=False):
        k = rec.target
        if k not in (BH, K2) or rec.scale != ("HJD" if k == BH else "BJD"):
            raise ValueError("Unknown target or time convention")
        t, cost, noise = map(float, (rec.jd, rec.cost, rec.forecast_sigma))
        if not np.isfinite([t, cost, noise]).all() or min(cost, noise) <= 0:
            raise ValueError("Invalid slot")
        if t <= history[k][:, 0].max():
            raise ValueError("Window must follow the last input observation")
        if k not in states:
            states[k] = (
                (*fit(history[k]), None)
                if k == BH
                else (*planet_fit(history[k], REFERENCE, jitter), REFERENCE)
            )
        pred, sd = measure(states[k], np.array([t]))
        effective = float(np.hypot(noise, jitter if k == K2 else 0))
        gain = float(0.5 * np.log1p((sd[0] / effective) ** 2))
        rows.append(
            dict(
                target=k,
                jd=t,
                scale=rec.scale,
                cost=cost,
                allowed=cost <= budget,
                unit="km/s" if k == BH else "m/s",
                forecast_sigma=noise,
                model_sigma=float(sd[0]),
                expected_rv=float(pred[0]),
                gain_nat=gain,
                gain_per_cost=gain / cost,
                days_ahead=float(t - history[k][:, 0].max()),
            )
        )
    return sorted(
        rows,
        key=lambda r: (not r["allowed"], -r["gain_per_cost"], r["target"], r["jd"]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("windows", type=Path)
    p.add_argument("--budget", type=float, required=True)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("out/plan"))
    p.add_argument("--jitter", type=float, default=15.0)
    args = p.parse_args()
    prepare(args.data, offline=True, controls=False)
    history = {
        k: np.vstack([t, *blocks, v])
        for k, (t, blocks, v) in campaigns(args.data).items()
    }
    ranked = rank(history, pd.read_csv(args.windows), args.budget, args.jitter)
    args.out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(ranked).to_csv(args.out / "ranking.csv", index=False)
    choice = next((x for x in ranked if x["allowed"]), None)
    result = dict(
        selected=choice,
        input_sha256=digest(args.windows),
        budget=args.budget,
        jitter_ms=args.jitter,
        assumption="single next visit; supplied visibility; fixed K2 ephemeris; uncalibrated long-term extrapolation",
    )
    (args.out / "next.json").write_text(
        json.dumps(result, allow_nan=False, indent=2), encoding="utf8"
    )
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
