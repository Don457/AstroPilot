"""Two real-data exercises: box search and causal, single-target RV replay."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.timeseries import BoxLeastSquares
from scipy.optimize import least_squares

SOURCES = [
    ("https://raw.githubusercontent.com/astropy/astropy-data/gh-pages/timeseries/"
     "kplr010666592-2009131110544_slc.fits",
     "b648bf31893ab3eca26260d6c3077ac0e650b712823ae1134381d356fdf64cba"),
    ("https://raw.githubusercontent.com/pranav-nagarajan/Gaia-BH1-Precision-RVs/main/all_data.csv",
     "7e97b46f9b08fe5bc4462f120dcb8cfa3f55f9cfbcedd5a87f043f5b18b244fc"),
]


def get_data(folder, offline):
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for url, digest in SOURCES:
        path = folder / url.split("/")[-1]
        if not path.exists() and not offline:
            import requests
            from requests.adapters import HTTPAdapter
            with requests.Session() as session:
                session.mount("https://", HTTPAdapter(max_retries=3))
                response = session.get(url, timeout=45)
                response.raise_for_status()
                raw = response.content
        else:
            raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Unexpected SHA256 for {path}. Check upstream before replacing it.")
        if not path.exists():
            path.write_bytes(raw)
        paths.append(path)
    return paths


def transit(path):
    data = fits.getdata(path, 1)
    t, y, s = (data[k].astype(float) for k in ("TIME", "PDCSAP_FLUX", "PDCSAP_FLUX_ERR"))
    ok = (data["SAP_QUALITY"] == 0) & np.isfinite(t+y+s) & (s > 0)
    t, y, s = t[ok], y[ok], s[ok]
    norm = np.median(y)
    bls = BoxLeastSquares(t, y/norm, s/norm)
    grid = bls.power(np.linspace(1, 4, 3001), np.arange(.06, .23, .02))
    k = grid.power.argmax()
    p, epoch, width = grid.period[k], grid.transit_time[k], grid.duration[k]
    stats = bls.compute_stats(p, width, epoch)
    summary = dict(samples=len(t), period_days=p, epoch_bkjd=epoch,
                   duration_hours=width*24, depth_ppm=grid.depth[k]*1e6,
                   odd_ppm=stats["depth_odd"][0]*1e6, even_ppm=stats["depth_even"][0]*1e6,
                   events=int(sum(stats["per_transit_count"] > 0)))
    phase = ((t-epoch)/p + .5) % 1 - .5
    return summary, (phase, (y/norm-1)*1e6)


def velocities(path):
    with open(path, newline="", encoding="utf8") as f:
        rows = [(float(r["HJD"]), float(r["RV"]), float(r["RV Error"]))
                for r in csv.DictReader(f) if r["Instrument"] == "FEROS"]
    data = np.array(sorted(rows))
    if data.shape != (53, 3) or not np.isfinite(data).all() or min(data[:, 2]) <= 0:
        raise ValueError("Unexpected FEROS series")
    return data


def orbit(t, params):
    period, e, phase, omega, amp, gamma = params
    mean = 2*np.pi*(t-2459800)/period + phase
    E = mean.copy()
    for _ in range(14):
        E -= (E-e*np.sin(E)-mean)/(1-e*np.cos(E))
    nu = np.arctan2(np.sqrt(1-e*e)*np.sin(E), np.cos(E)-e)
    return gamma + amp*(np.cos(nu+omega) + e*np.cos(omega))


def fit(rows, previous=None):
    t, y, s = rows.T
    starts = [previous] if previous is not None else [
        [185, .4, phase, angle, 65, 45]
        for phase in np.arange(0, 6, 1.5) for angle in (0, 3)]
    fits = [least_squares(lambda x: (orbit(t, x)-y)/s, start, x_scale="jac",
                          bounds=([160, 0, -30, -30, 0, -300],
                                  [210, .85, 30, 30, 300, 300])) for start in starts]
    best = min((r for r in fits if r.success), key=lambda r: r.cost)
    if np.linalg.matrix_rank(best.jac) < 6:
        raise ValueError("Orbit is underconstrained")
    return best.x, np.linalg.pinv(best.jac.T @ best.jac)


def uncertainty(times, params, cov):
    # Central differences for the local predictive standard deviation.
    delta = np.eye(6)*1e-5
    J = np.array([(orbit(times, params+h)-orbit(times, params-h))/2e-5 for h in delta]).T
    return np.sqrt(np.maximum(0, np.sum((J @ cov)*J, axis=1)))


def replay(history, windows, policy, budget):
    if policy not in ("adaptive", "first", "middle") or not 0 <= budget <= len(windows):
        raise ValueError("Unknown policy or invalid budget")
    params, cov = fit(history)
    actions = []
    for block in windows[:budget]:
        times = block[:, 0]
        spread = uncertainty(times, params, cov)
        i = {"adaptive": int(np.argmax(spread)), "first": 0, "middle": len(times)//2}[policy]
        pred = orbit(times, params)[i]
        # Only now reveal the selected row; bypassed dates expire.
        row = block[i]
        history = np.vstack([history, row])
        params, cov = fit(history, params)
        actions.append(dict(hjd=row[0], predicted=pred, observed=row[1],
                            sigma_model=spread[i], period_after_days=params[0],
                            options_hjd=times.tolist(), options_sigma=spread.tolist()))
    return params, actions


def run(paths, budget):
    phot, phase = transit(paths[0])
    rv = velocities(paths[1])
    history, pool, test = rv[:35], rv[35:50], rv[50:]
    results = {}
    for policy in ("adaptive", "first", "middle"):
        params, actions = replay(history, np.split(pool, 3), policy, budget)
        error = orbit(test[:, 0], params)-test[:, 1]
        results[policy] = dict(actions=actions, params=params.tolist(),
                               test_residual_kms=error.tolist(),
                               test_rmse_kms=float(np.sqrt(np.mean(error**2))))
    return dict(transit=phot, visits=budget, feros_split=[len(history), len(pool), len(test)],
                policies=results, sources=SOURCES), phase, rv


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("out"))
    parser.add_argument("--budget", type=int, choices=range(4), default=3)
    args = parser.parse_args()
    result, phase, rv = run(get_data(args.data, args.offline), args.budget)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"results.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print(result["transit"])
    for name, item in result["policies"].items():
        print(name, item["params"], "RMSE", item["test_rmse_kms"])
    from report import render
    render(args.out, result, phase, rv, orbit)
