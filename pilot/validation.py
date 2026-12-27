"""Stress tests on authentic time grids and a held-out instrument check."""

import numpy as np
import pandas as pd
from astropy.io import fits
from astropilot import orbit
from .photometry import evaluate


def injection(path):
    # Use synthetic flux on a real time grid; never mix these with observed targets.
    data = fits.getdata(path, 1)
    t = data["TIME"].astype(float)
    y = data["PDCSAP_FLUX"].astype(float)
    s = data["PDCSAP_FLUX_ERR"].astype(float)
    rng = np.random.default_rng(20261227)
    valid = np.isfinite(t + y + s) & (data["SAP_QUALITY"] == 0) & (s > 0) & (y > 0)
    norm = np.median(y[valid])
    records = []
    for period in (1.725, 3.153, 5.317):
        for phase in (0.15, 0.63):
            mid = t[valid][0] + phase * period
            inside = np.abs((t - mid + period / 2) % period - period / 2) < 0.055
            # Paired experiments share a realization of white noise plus smooth modulation.
            flux = (
                norm * (1 + 0.00035 * np.sin(2 * np.pi * t / 8.6))
                + rng.normal(size=len(t)) * s
            )
            flux[~valid] = np.nan
            for depth in (0, 80, 400, 2000):
                signal = flux * (1 - inside * depth / 1e6)
                recovered = evaluate(path.name, t, signal, s, data["SAP_QUALITY"])
                p = recovered["period_d"]
                ratio = p / period
                status = (
                    "control"
                    if depth == 0
                    else (
                        "period"
                        if abs(ratio - 1) < 0.01
                        else "alias"
                        if min(abs(ratio / 0.5 - 1), abs(ratio / 2 - 1)) < 0.01
                        else "miss"
                    )
                )
                records.append(
                    dict(
                        injected_d=period,
                        phase=phase,
                        ppm=depth,
                        best_d=p,
                        status=status,
                    )
                )
    return records


def external_check(path, params):
    df = pd.read_csv(path)
    out = {}
    for name, frame in df[df.Instrument != "FEROS"].groupby("Instrument"):
        frame = frame.sort_values("HJD")
        delta = frame.RV.to_numpy() - orbit(frame.HJD.to_numpy(), params)
        n = max(2, len(delta) // 3)
        offset = float(np.median(delta[:n]))
        errors = delta[n:] - offset
        out[name] = dict(
            calibration=n,
            test=len(errors),
            offset_kms=offset,
            rmse_kms=float(np.sqrt(np.mean(errors**2))),
            median_error_kms=float(frame["RV Error"].iloc[n:].median()),
            residual_kms=errors.tolist(),
        )
    return out
