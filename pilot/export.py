"""Write local-only, typed archive fixtures for the OrbitTriage team."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from .data import prepare, digest
from .photometry import normalize, search
from .replay import BH, K2, campaigns


def export(data, out):
    inputs = prepare(data, True, False)
    out.mkdir(exist_ok=True, parents=True)
    manifest = {}
    for name in sorted(inputs):
        if not name.endswith(".fits"):
            continue
        rows = fits.getdata(data / name, 1)
        t, f, s = normalize(
            *(
                rows[k].astype(float)
                for k in ("TIME", "PDCSAP_FLUX", "PDCSAP_FLUX_ERR")
            ),
            rows["SAP_QUALITY"],
            name.startswith("ktwo"),
        )
        if not np.all(np.diff(t) > 0):
            raise ValueError("Unsorted cadence times")
        file = out / (name.split("-")[0] + ".csv")
        pd.DataFrame(dict(day=t + 2454833, flux=f, sigma=s)).to_csv(file, index=False)
        manifest[file.name] = dict(
            input=name,
            rows=len(t),
            sha256=digest(file),
            clock="BJD (TIME + 2454833)",
            fit="directed" if name.startswith("ktwo") else "default",
        )
    for target, (train, blocks, test) in campaigns(data).items():
        mult = 1.0 if target == BH else 0.001
        base = "feros" if target == BH else "harpsn"
        for label, rows in zip(
            ["train", "round1", "round2", "round3", "holdout"], [train, *blocks, test]
        ):
            frame = pd.DataFrame(
                dict(
                    day=rows[:, 0],
                    rv_kms=rows[:, 1] * mult,
                    sigma_kms=rows[:, 2] * mult,
                )
            )
            file = out / f"{base}_{label}.csv"
            frame.to_csv(file, index=False)
            manifest[file.name] = dict(
                input="all_data.csv" if target == BH else "k2-131.txt",
                rows=len(rows),
                sha256=digest(file),
                clock="HJD" if target == BH else "BJD assumed",
                target=target,
            )
    phot = search(next(data / name for name in inputs if name.startswith("ktwo")))
    meta = dict(
        inputs=inputs,
        files=manifest,
        planet=dict(period_d=phot["period_d"], epoch_bjd=phot["epoch_bjd"]),
        warning="RV tables are absolute single-instrument velocities. No AL residuals included. Do not combine time standards.",
    )
    (out / "bridge.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("out/orbitriage"))
    args = p.parse_args()
    print(len(export(args.data, args.out)["files"]), "files written")
