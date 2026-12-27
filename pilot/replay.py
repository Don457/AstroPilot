"""A virtual budget across two historical campaigns, with held-out scoring."""

import numpy as np
import pandas as pd
from astropy.constants import G, M_sun
from astropilot import orbit, fit, uncertainty, velocities

BH = "Gaia BH1"
K2 = "K2-131"
REFERENCE = (0.3693038, 2457582.9360)


def mass_function(p):
    period, e, _, _, amp, _ = p
    return float(
        period
        * 86400
        * (amp * 1000) ** 3
        * (1 - e * e) ** 1.5
        / (2 * np.pi * G.value * M_sun.value)
    )


def planet_basis(t, ephemeris):
    period, t0 = ephemeris
    return np.column_stack([np.ones_like(t), -np.sin(2 * np.pi * (t - t0) / period)])


def planet_fit(rows, ephemeris, jitter):
    t, v, s = rows.T
    err = np.hypot(s, jitter)
    x = planet_basis(t, ephemeris) / err[:, None]
    if np.linalg.matrix_rank(x) < 2:
        raise ValueError("No phase leverage")
    return np.linalg.lstsq(x, v / err, rcond=None)[0], np.linalg.inv(x.T @ x)


def measure(state, times):
    p, cov, ephem = state
    if ephem is None:
        return orbit(times, p), uncertainty(times, p, cov)
    x = planet_basis(times, ephem)
    return x @ p, np.sqrt(np.maximum(0, np.sum((x @ cov) * x, axis=1)))


def campaigns(folder):
    k = pd.read_csv(folder / "k2-131.txt", sep=r"\s+")
    k = (
        k[k.tel == "harps-n"]
        .sort_values("time")[["time", "mnvel", "errvel"]]
        .to_numpy(float)
    )
    bh = velocities(folder / "all_data.csv")
    if k.shape != (39, 3) or not np.isfinite(k).all() or min(k[:, 2]) <= 0:
        raise ValueError("Unexpected HARPS-N input")
    return {
        BH: (bh[:35], np.split(bh[35:50], 3), bh[50:]),
        K2: (k[:13], np.split(k[13:32], [8, 13]), k[32:]),
    }


def choose(options, policy, round_no):
    """Options contain no future RVs or realized errors."""
    if policy == "gain":
        return max(options, key=lambda a: a["score"])
    if policy not in ("fixed", "rotate"):
        raise ValueError("Invalid policy")
    wanted = [BH, K2][round_no % 2]
    eligible = [a for a in options if a["target"] == wanted] or options
    if policy == "fixed":
        return eligible[len(eligible) // 2]
    return max(eligible, key=lambda a: a["score"])


def play(data, ephem, budget, policy, costs, jitter=15.0, initial=None):
    if (
        type(budget) != int
        or budget < 0
        or any(type(costs[k]) != int or costs[k] < 1 for k in data)
    ):
        raise ValueError("Budget and costs must be integer units, costs positive")
    train = {k: v[0].copy() for k, v in data.items()}

    def refit(k):
        if k == BH:
            return (*fit(train[k], states[k][0]), None)
        return (*planet_fit(train[k], ephem, jitter), ephem)

    states = {
        BH: (*(initial if initial is not None else fit(train[BH])), None),
        K2: (*planet_fit(train[K2], ephem, jitter), ephem),
    }
    noise = {
        k: float(np.hypot(np.median(rows[:, 2]), jitter if k == K2 else 0))
        for k, rows in train.items()
    }
    left = budget
    log = []
    for r in range(3):
        options = []
        for k, (_, blocks, _) in data.items():
            if left < costs[k]:
                continue
            dates = blocks[r][:, 0]
            pred, spread = measure(states[k], dates)
            for j, t in enumerate(dates):
                gain = 0.5 * np.log1p((spread[j] / noise[k]) ** 2)
                options.append(
                    dict(
                        target=k,
                        index=j,
                        time=float(t),
                        predicted=float(pred[j]),
                        sigma=float(spread[j]),
                        gain_nat=float(gain),
                        cost=costs[k],
                        score=float(gain / costs[k]),
                    )
                )
        if not options:
            break
        action = choose(options, policy, r)
        k = action["target"]
        # Only the selected data cross the scheduling boundary.
        row = data[k][1][r][action["index"]]
        train[k] = np.vstack([train[k], row])
        left -= costs[k]
        states[k] = refit(k)
        log.append(
            dict(
                round=r + 1,
                chosen=action,
                observed=float(row[1]),
                error=float(row[2]),
                remaining=left,
                options=options,
                after=states[k][0].tolist(),
            )
        )
    scores = {}
    for k, (_, _, test) in data.items():
        pred, _ = measure(states[k], test[:, 0])
        scores[k] = dict(
            n=len(test),
            rmse=float(np.sqrt(np.mean((pred - test[:, 1]) ** 2))),
            unit="km/s" if k == BH else "m/s",
            residual=(pred - test[:, 1]).tolist(),
            fitted=states[k][0].tolist(),
        )
    return dict(actions=log, remaining=left, scores=scores, noise=noise)


def benchmark(folder, phot, budget, costs, jitter):
    data = campaigns(folder)
    ephem = (phot["period_d"], phot["epoch_bjd"])
    first = fit(data[BH][0])
    experiments = {}
    for mode, prior in [("photometry", ephem), ("reference", REFERENCE)]:
        experiments[mode] = {
            policy: play(data, prior, budget, policy, costs, jitter, first)
            for policy in ("gain", "fixed", "rotate")
        }
    # Separate retrospective validation. No full-data parameter feeds play().
    full = velocities(folder / "all_data.csv")
    p, _ = fit(full)
    residual = (orbit(full[:, 0], p) - full[:, 1]) / full[:, 2]
    report = dict(
        period_d=p[0],
        eccentricity=p[1],
        semiamplitude_kms=p[4],
        mass_function_solar=mass_function(p),
        reduced_chi2=float(residual @ residual / (len(full) - len(p))),
    )
    from .validation import external_check

    report["external"] = external_check(folder / "all_data.csv", p)
    return dict(
        budget=budget,
        costs=costs,
        jitter_ms=jitter,
        experiments=experiments,
        full_feros=report,
        splits={
            k: [len(t), [len(b) for b in blocks], len(v)]
            for k, (t, blocks, v) in data.items()
        },
        reference=REFERENCE,
        phase_drift_cycles=float(
            (
                (data[K2][2][-1, 0] - ephem[1]) / ephem[0]
                - (data[K2][2][-1, 0] - REFERENCE[1]) / REFERENCE[0]
                + 0.5
            )
            % 1
            - 0.5
        ),
    )
