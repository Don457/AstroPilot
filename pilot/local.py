"""Optional GaiaSource coverage checks. No discovery, source IDs or paths in reports."""

import numpy as np


def audit(path):
    from pyarrow.parquet import ParquetFile
    from .matching import audit_crossmatch

    table = ParquetFile(path)
    names = set(table.schema.names)
    cols = [
        "phot_g_mean_mag",
        "radial_velocity",
        "ra",
        "dec",
        "pmra",
        "pmdec",
        "ref_epoch",
    ]
    missing = set(cols) - names
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
    d = table.read(columns=cols).to_pandas()
    bins = [-np.inf, 12, 15, 18, np.inf]
    counts = []
    for lo, hi in zip(bins, bins[1:]):
        part = d[(d.phot_g_mean_mag >= lo) & (d.phot_g_mean_mag < hi)]
        counts.append([len(part), int(np.isfinite(part.radial_velocity).sum())])
    complete = d[np.isfinite(d[cols[2:]]).all(axis=1)].head(200)
    a = [
        dict(
            ra_deg=float(r.ra),
            dec_deg=float(r.dec),
            pmra_mas_yr=float(r.pmra),
            pmdec_mas_yr=float(r.pmdec),
            ref_epoch=float(r.ref_epoch),
        )
        for r in complete.itertuples()
    ]
    # Identity round trip against Astropy propagated positions; this is not a second survey.
    moved = None
    if a:
        from astropy.coordinates import SkyCoord
        from astropy.time import Time
        import astropy.units as u

        pos = SkyCoord(
            complete.ra.to_numpy() * u.deg,
            complete.dec.to_numpy() * u.deg,
            pm_ra_cosdec=complete.pmra.to_numpy() * u.mas / u.yr,
            pm_dec=complete.pmdec.to_numpy() * u.mas / u.yr,
            distance=100 * u.pc,
            radial_velocity=0 * u.km / u.s,
            obstime=Time(complete.ref_epoch.to_numpy(), format="jyear", scale="tcb"),
        )
        old = pos.apply_space_motion(Time(2000, format="jyear", scale="tcb"))
        b = [dict(ra_deg=float(i.ra.deg), dec_deg=float(i.dec.deg)) for i in old]
        raw = [dict(ra_deg=i["ra_deg"], dec_deg=i["dec_deg"]) for i in a]
        moved = dict(
            raw=audit_crossmatch(raw, b)["counts"],
            corrected=audit_crossmatch(a, b, 1, 2017.5, 2000, 2000)["counts"],
        )
    return dict(
        rows=len(d),
        g_missing=int((~np.isfinite(d.phot_g_mean_mag)).sum()),
        coverage=counts,
        matched_control=moved,
        has_astrometric_input=set(
            ["t_ast_yr", "psi", "plx_factor", "ast_obs", "ast_err", "transit_id"]
        )
        <= names,
        scope="catalog_quality_only",
        discovery="untestable_local",
    )
