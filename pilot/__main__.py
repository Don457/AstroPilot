"""Run with python -m pilot. Outputs are self-contained and require no service."""

import argparse
import json
import platform
from pathlib import Path
import importlib.metadata as metadata

import numpy as np
from .data import digest, prepare
from .photometry import control_tables, search
from .replay import BH, K2, benchmark


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("out/lab"))
    p.add_argument("--gaia", type=Path, help="Optional local GaiaSource Parquet file")
    p.add_argument("--no-controls", action="store_true")
    p.add_argument("--bh-cost", type=int, choices=range(1, 4), default=1)
    p.add_argument("--planet-cost", type=int, choices=range(1, 4), default=1)
    p.add_argument(
        "--jitter", type=float, default=15.0, help="Assumed HARPS-N jitter in m/s"
    )
    args = p.parse_args()
    if not np.isfinite(args.jitter) or args.jitter < 0:
        p.error("jitter must be finite and nonnegative")
    pinned = prepare(args.data, args.offline, not args.no_controls)
    phot = [search(args.data / n) for n in sorted(pinned) if n.endswith(".fits")]
    k2 = next(x for x in phot if x["target"] == K2)
    costs = {BH: args.bh_cost, K2: args.planet_cost}
    runs = [
        benchmark(args.data, k2, b, costs, args.jitter)
        for b in range(3 * max(costs.values()) + 1)
    ]
    from .validation import injection

    checks = injection(args.data / phot[0]["source"])
    report = dict(injections=checks, phot=phot, runs=runs, gaia=None, controls=None)
    if not args.no_controls:
        report["controls"] = {
            str(t): control_tables(args.data, t) for t in (8, 10, 12, 15)
        }
    if args.gaia:
        from .local import audit

        report["gaia"] = audit(args.gaia)
        report["gaia"]["sha256"] = digest(args.gaia)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    (out / "report.json").write_text(payload, encoding="utf8")
    template = Path(__file__).with_name("page.html").read_text(encoding="utf8")
    (out / "index.html").write_text(
        template.replace("__PAYLOAD__", payload.replace("<", r"\u003c")),
        encoding="utf8",
    )
    with (out / "events.jsonl").open("w", encoding="utf8") as f:
        for run in runs:
            for mode, strategies in run["experiments"].items():
                for strategy, result in strategies.items():
                    for action in result["actions"]:
                        print(
                            json.dumps(
                                dict(
                                    budget=run["budget"],
                                    mode=mode,
                                    policy=strategy,
                                    **action,
                                )
                            ),
                            file=f,
                        )
    manifest = dict(
        python=platform.python_version(),
        packages={
            k: metadata.version(k)
            for k in ("numpy", "astropy", "scipy", "pandas", "requests")
        },
        inputs=pinned,
        code={
            p.name: digest(p)
            for p in [
                Path(__file__).resolve().parent.parent / "astropilot.py",
                *sorted(Path(__file__).parent.glob("*.py")),
                Path(__file__).with_name("page.html"),
            ]
        },
        outputs={
            k: digest(out / k) for k in ["report.json", "events.jsonl", "index.html"]
        },
    )
    if args.gaia:
        manifest["packages"]["pyarrow"] = metadata.version("pyarrow")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(out / "index.html")


if __name__ == "__main__":
    main()
