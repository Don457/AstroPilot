"""Blind Kepler box searches and a separately labelled targeted K2 search."""

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.timeseries import BoxLeastSquares
from scipy.ndimage import median_filter


def search(path):
    rows = fits.getdata(path, 1)
    t, y, s = (
        rows[k].astype(float) for k in ("TIME", "PDCSAP_FLUX", "PDCSAP_FLUX_ERR")
    )
    return evaluate(path.name, t, y, s, rows["SAP_QUALITY"])


def evaluate(filename, t, y, s, quality):
    directed = filename.startswith("ktwo")
    t, f, err = normalize(t, y, s, quality, directed)
    periods = np.linspace(0.366, 0.373, 701) if directed else np.linspace(1, 6, 5001)
    widths = [0.03, 0.04, 0.05, 0.06] if directed else np.arange(0.08, 0.19, 0.02)
    bls = BoxLeastSquares(t, f, err)
    power = bls.power(periods, widths)
    k = power.power.argmax()
    p, w, t0 = power.period[k], power.duration[k], power.transit_time[k]
    phase = ((t - t0) / p + 0.5) % 1 - 0.5
    cycle = np.rint((t - t0) / p).astype(int)
    in_box = abs(phase) < w / (2 * p)
    opposite = abs(phase) > 0.5 - w / (2 * p)
    base = np.median(f[~(in_box | opposite)])
    # Use independent event medians instead of treating adjacent cadences as independent.
    events = (
        pd.DataFrame(dict(n=cycle[in_box], depth=(base - f[in_box]) * 1e6))
        .groupby("n")
        .depth.median()
    )
    odd, even = [events[events.index % 2 == j] for j in (1, 0)]
    flags = []
    if min(len(odd), len(even)) < 2:
        flags.append("few_events")
    else:
        se = np.hypot(odd.sem(), even.sem())
        if abs(odd.mean() - even.mean()) > 3 * se:
            flags.append("odd_even")
    secondary = float((base - np.median(f[opposite])) * 1e6) if opposite.any() else None
    if secondary is None:
        flags.append("no_secondary_coverage")
    elif secondary > 0.2 * power.depth[k] * 1e6:
        flags.append("secondary_check")
    if k in (0, len(periods) - 1):
        flags.append("grid_edge")
    bins = (
        pd.DataFrame(dict(phase=phase, ppm=(f - 1) * 1e6))
        .groupby(pd.cut(phase, np.linspace(-0.5, 0.5, 101)), observed=True)
        .median()
    )
    return dict(
        source=filename,
        target="K2-131" if directed else "KIC " + filename[4:13].lstrip("0"),
        mode="directed" if directed else "blind_grid",
        samples=len(t),
        discarded=len(quality) - len(t),
        period_d=float(p),
        epoch_bjd=float(t0 + 2454833),
        width_h=float(24 * w),
        depth_ppm=float(power.depth[k] * 1e6),
        events=len(events),
        odd_ppm=float(odd.mean()) if len(odd) else None,
        even_ppm=float(even.mean()) if len(even) else None,
        opposite_ppm=secondary,
        flags=flags,
        curve=bins.round(6).values.tolist(),
    )


def control_tables(folder, min_mes=10.0, max_odd=3.0):
    """Transparent cuts on upstream examples; no training or label-based optimization."""
    output = {}
    for tag in ("inj", "scr", "obs"):
        df = pd.read_csv(
            folder / f"{tag}_subset.csv",
            usecols=["tic", "planetno", "per", "MES", "N_transit", "sig_dep"],
        )
        finite = np.isfinite(df[["MES", "N_transit", "sig_dep", "per"]]).all(axis=1)
        coverage = finite & (df.N_transit >= 3) & (df.per > 0)
        strong = coverage & (df.MES >= min_mes)
        retained = strong & (df.sig_dep.abs() <= max_odd)
        by_period = []
        for lo, hi in [(0, 2), (2, 5), (5, 10), (10, np.inf)]:
            band = (df.per >= lo) & (df.per < hi)
            by_period.append([int(band.sum()), int((band & retained).sum())])
        output[tag] = dict(
            total=len(df),
            finite=int(finite.sum()),
            coverage=int(coverage.sum()),
            signal=int(strong.sum()),
            retained=int(retained.sum()),
            by_period=by_period,
        )
    return output


def normalize(t, y, s, quality, directed=False):
    """Shared reduction for BLS and the OrbitTriage CSV export."""
    ok = (quality == 0) & np.isfinite(t + y + s) & (s > 0) & (y > 0)
    t, y, s = t[ok], y[ok], s[ok]
    if len(t) < 100:
        raise ValueError("Insufficient light curve coverage")
    trend = median_filter(y, 25 if directed else 61, mode="nearest")
    keep = np.abs(y / trend - 1) < (0.003 if directed else 0.05)
    if keep.sum() < 100:
        raise ValueError("Too few cadences after detrending")
    t, f, err = t[keep], (y / trend)[keep], (s / trend)[keep]
    return t, f, err
