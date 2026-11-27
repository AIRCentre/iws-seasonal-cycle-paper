#!/usr/bin/env python3
"""Mixed-layer depth against the occurrence cycle.

Reads the per-vignette MLD that sample_mld.py writes (sample_mld.py runs in its own environment;
this script reads only its CSV). Each band's or center's MLD per year-month is the mean over its
panel vignettes that carry a value (sampled where occurrence is measured), then the mean over
years per calendar month; the climatology is by calendar month already. MLD is a comparison field.
The three-years-per-month rule is not applied to it; the years behind each month are reported.

Against the occurrence cycle (robust.py): the correlation of the two twelve-month cycles (about two
degrees of freedom, so the lag is the main number) and the lag between their maxima,
each maximum taken from the fitted annual harmonic. Lag = occurrence maximum minus MLD maximum, in
months, wrapped to (-6, 6].

--mld-only computes the MLD side alone, from the panel and the centers, without the occurrence
cycle: each unit's MLD cycle, the maximum of its annual harmonic, its deepest and shallowest months
and the fewest years behind a month.

    python analysis/mld/compare_mld.py --selftest
    python analysis/mld/compare_mld.py --run-dir runs/<run>
    python analysis/mld/compare_mld.py --run-dir runs/<run> --mld-only
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "analysis" / "seasonal"))
import common as c  # noqa: E402
import robust as rb  # noqa: E402
import variants as var  # noqa: E402

MLD = REPO / "data" / "derived" / "metadata_mld.csv.gz"
MLD_PROV = REPO / "data" / "derived" / "metadata_mld.provenance.csv"


def mld_cycle(df, field, group):
    """Per group and calendar month: MLD mean over years (or over vignettes, for the climatology)."""
    v = df[df[field].notna()]
    if field == "mld_clim_m":
        s = v.groupby([group, "cal_month"])[field].mean().rename("mld").reset_index()
        s["n_years"] = np.nan
        return s
    ym = v.groupby([group, "cal_year", "cal_month"])[field].mean().rename("mld").reset_index()
    return ym.groupby([group, "cal_month"]).agg(mld=("mld", "mean"), n_years=("mld", "size")).reset_index()


def harmonic_phase(values_by_month):
    """Month of the maximum of the annual harmonic fitted to twelve values (NaN if fewer than 4)."""
    Y = np.full((1, 12), np.nan)
    for m, v in values_by_month.items():
        Y[0, int(m) - 1] = v
    _, ph = rb.amplitude_from_matrix(Y, 1)
    return float(ph)


def wrap_lag(x):
    """Months wrapped to (-6, 6]."""
    return -((-(np.asarray(x) + 6)) % 12) + 6


def mld_side(m):
    """The MLD half of the comparison for one unit's cycle (rows cal_month, mld, n_years): months with
    a value, the maximum of the fitted annual harmonic (the one the lag uses), the deepest and the
    shallowest calendar month with their depths, and the fewest years behind a month."""
    row = {"mld_months": len(m)}
    if len(m):
        deep, shallow = m.loc[m["mld"].idxmax()], m.loc[m["mld"].idxmin()]
        row.update(mld_max=harmonic_phase(dict(zip(m["cal_month"], m["mld"]))),
                   deepest_month=int(deep["cal_month"]), deepest_m=float(deep["mld"]),
                   shallowest_month=int(shallow["cal_month"]), shallowest_m=float(shallow["mld"]),
                   mld_years_min=m["n_years"].min())
    return row


def mld_sides(mcyc, group):
    return pd.DataFrame([{group: g, **mld_side(m)} for g, m in mcyc.groupby(group)])


def compare(occ_cycle, mcyc, group):
    rows = []
    for g, o in occ_cycle.groupby(group):
        m = mcyc[mcyc[group] == g]
        j = o.merge(m, on="cal_month")
        row = {group: g, "months": len(j)}
        if len(j) >= 4:
            row["r"] = float(np.corrcoef(j["mean"], j["mld"])[0, 1])
            po = harmonic_phase(dict(zip(o["cal_month"], o["mean"])))
            side = mld_side(m)
            row.update(occurrence_max=po, mld_max=side["mld_max"], lag=float(wrap_lag(po - side["mld_max"])),
                       mld_years_min=side["mld_years_min"])
        rows.append(row)
    return pd.DataFrame(rows)


def selftest():
    fails = []

    def check(name, got, want, tol=1e-9):
        ok = np.allclose(got, want, atol=tol, rtol=0, equal_nan=True)
        print(f"  {name}: {'PASS' if ok else 'FAIL'}" + ("" if ok else f" (got {got}, want {want})"))
        if not ok:
            fails.append(name)

    # Lags wrap to (-6, 6]: 7 -> -5, -7 -> 5, 6 -> 6, -6 -> 6, 0 -> 0
    check("wrap", list(wrap_lag([7, -7, 6, -6, 0])), [-5, 5, 6, 6, 0])
    # Occurrence peaks in August (1 + 0.5 cos(2 pi (m - 8)/12)); MLD deepest in February
    # (50 + 30 cos(2 pi (m - 2)/12)). Correlation -1; lag 8 - 2 = 6.
    m = np.arange(1, 13)
    occ_c = pd.DataFrame({"band": "x", "cal_month": m, "mean": 1 + 0.5 * np.cos(2 * np.pi * (m - 8) / 12)})
    mc = pd.DataFrame({"band": "x", "cal_month": m, "mld": 50 + 30 * np.cos(2 * np.pi * (m - 2) / 12), "n_years": 4})
    r = compare(occ_c, mc, "band").iloc[0]
    check("compare", [r["r"], r["occurrence_max"], r["mld_max"], r["lag"]], [-1.0, 8.0, 2.0, 6.0])
    # MLD cycle from vignettes: band x, January of 2022 (depths 10, 20) and 2023 (30): year means 15
    # and 30, mean over years 22.5 from 2 years. Climatology: mean over vignettes, 20.
    v = pd.DataFrame({"band": "x", "cal_year": [2022, 2022, 2023], "cal_month": 1, "mld_rep_m": [10.0, 20.0, 30.0],
                      "mld_clim_m": [20.0, 20.0, 20.0]})
    s = mld_cycle(v, "mld_rep_m", "band").iloc[0]
    check("MLD cycle", [s["mld"], s["n_years"]], [22.5, 2])
    check("MLD climatology", mld_cycle(v, "mld_clim_m", "band")["mld"].iloc[0], 20.0)

    # Synthetic cycles. For twelve equally spaced months, cos(w(m - a)) and cos(w(m - b)) correlate at
    # exactly cos(w(a - b)), w = 2 pi / 12, and the fitted harmonic of an exact cosine peaks at its own
    # phase, so every value below follows in closed form.
    def cyc(peak, base=1.0, amp=0.5, months=m):
        return base + amp * np.cos(2 * np.pi * (np.asarray(months) - peak) / 12)

    def one(po, pm, months=m):
        o = pd.DataFrame({"band": "x", "cal_month": m, "mean": cyc(po)})
        mm = pd.DataFrame({"band": "x", "cal_month": months, "mld": cyc(pm, 50, 30, months), "n_years": 5})
        return compare(o, mm, "band").iloc[0]
    # Quarter period: occurrence peaks in May, MLD in February. r = cos(pi/2) = 0; lag 5 - 2 = 3.
    r = one(5, 2)
    check("quadrature", [r["r"], r["lag"]], [0.0, 3.0])
    # Across the turn of the year: occurrence in January, MLD in November. Lag 1 - 11 = -10, wrapped to
    # 2; r = cos(2 pi * 2 / 12) = 0.5.
    r = one(1, 11)
    check("wrap across the year", [r["r"], r["occurrence_max"], r["mld_max"], r["lag"]], [0.5, 1.0, 11.0, 2.0])
    # In phase, both in August: r = 1, lag 0.
    r = one(8, 8)
    check("in phase", [r["r"], r["lag"]], [1.0, 0.0])
    # A maximum in December is month 12, not 0: MLD in December, occurrence in June, lag 6 - 12 = -6,
    # wrapped to 6; r = cos(pi) = -1.
    r = one(6, 12)
    check("December maximum", [r["mld_max"], r["lag"], r["r"]], [12.0, 6.0, -1.0])
    # MLD with March to June missing (8 months): an exact cosine plus a constant is still fitted
    # exactly, so its maximum stays at February; occurrence in August, lag 6. The correlation runs on
    # the 8 shared months, cos(pi) = -1 on each, so r = -1.
    r = one(8, 2, months=[1, 2, 7, 8, 9, 10, 11, 12])
    check("MLD with months missing", [r["months"], r["mld_max"], r["lag"], r["r"]], [8, 2.0, 6.0, -1.0])
    # Three shared months: too few for r or lag.
    r = one(8, 2, months=[1, 2, 3])
    check("three months, no comparison", [r["months"], "r" in r.index and np.isfinite(r["r"])], [3, False])

    # The MLD side alone. Band a: 50 + 30 cos(w(m - 2)), deepest February (80 m), shallowest August
    # (20 m), harmonic maximum 2. Band b: 40 + 10 cos(w(m - 8)), the southern-hemisphere mirror,
    # deepest August (50 m), shallowest February (30 m), maximum 8. Years 4 and 3: the fewest is 3.
    mc = pd.concat([pd.DataFrame({"band": "a", "cal_month": m, "mld": cyc(2, 50, 30), "n_years": 4}),
                    pd.DataFrame({"band": "b", "cal_month": m, "mld": cyc(8, 40, 10),
                                  "n_years": [3] + [4] * 11})])
    s = mld_sides(mc, "band").set_index("band")
    check("MLD side, band a", s.loc["a", ["mld_months", "mld_max", "deepest_month", "deepest_m",
                                            "shallowest_month", "shallowest_m", "mld_years_min"]].astype(float).tolist(),
          [12, 2.0, 2, 80.0, 8, 20.0, 4])
    check("MLD side, band b", s.loc["b", ["mld_max", "deepest_month", "deepest_m", "shallowest_month",
                                            "shallowest_m", "mld_years_min"]].astype(float).tolist(),
          [8.0, 8, 50.0, 2, 30.0, 3])
    # The MLD side and compare() agree on the MLD maximum: one implementation.
    o = pd.DataFrame({"band": "a", "cal_month": m, "mean": cyc(7)})
    check("MLD side matches compare", compare(o, mc[mc["band"] == "a"], "band").iloc[0]["mld_max"],
          s.loc["a", "mld_max"])

    print(f"=== {'all passed' if not fails else str(len(fails)) + ' failed: ' + ', '.join(fails)} ===")
    return not fails


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run-dir", type=Path)
    ap.add_argument("--mld-only", action="store_true",
                    help="the MLD side alone, from the panel and the centers without the occurrence cycle")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.run_dir is None:
        sys.exit("refusing: --run-dir is required")
    cfg = c.load_config()
    panel_path = a.run_dir / "panel" / "analysis_panel.csv.gz"
    band_path = a.run_dir / "robust" / "band_cycle.csv"
    centers_path = a.run_dir / "centers" / "vignette_center.csv.gz"
    c.require(panel_path, centers_path, MLD, MLD_PROV, *([] if a.mld_only else [band_path]))
    t0, tick = c.utc_now(), time.time()
    out = a.run_dir / "mld"
    out.mkdir(parents=True, exist_ok=True)

    panel = pd.read_csv(panel_path, dtype={"esa_id": str, "date": str, "ym": str})
    cfg = var.resolve_years(cfg, panel)
    df, sel = var.select_panel(panel, cfg)
    del panel
    mld = pd.read_csv(MLD, dtype={"esa_id": str})
    n0 = len(df)
    df = df.merge(mld, on="esa_id", how="left", validate="one_to_one")
    df = df.merge(pd.read_csv(centers_path, dtype={"esa_id": str}), on="esa_id", how="left", validate="one_to_one")
    if len(df) != n0:
        raise ValueError("the MLD or centers join changed the panel's row count")
    counts = {**sel, "n_panel": n0, **{f"with_{f}": int(df[f].notna().sum()) for f in cfg["mld"]["fields"]}}

    tables = []
    bands = None if a.mld_only else pd.read_csv(band_path)
    for field in cfg["mld"]["fields"]:
        mc = mld_cycle(df, field, "band")
        mc.assign(field=field).to_csv(out / f"band_{field}_cycle.csv", index=False)
        tables.append((mld_sides(mc, "band") if a.mld_only else compare(bands, mc, "band"))
                      .assign(field=field, unit="band"))
    for rule in [col for col in df.columns if col.startswith("center_")]:
        sub = df[df[rule].notna()]
        cc = None
        if not a.mld_only:
            cpath = a.run_dir / "robust" / f"{rule}_cycle.csv"
            c.require(cpath)
            cc = pd.read_csv(cpath).rename(columns={rule: "unit_id"})
        for field in cfg["mld"]["fields"]:
            mc = mld_cycle(sub, field, rule).rename(columns={rule: "unit_id"})
            mc.assign(field=field).to_csv(out / f"{rule}_{field}_cycle.csv", index=False)
            tables.append((mld_sides(mc, "unit_id") if a.mld_only else compare(cc, mc, "unit_id"))
                          .assign(field=field, unit=rule))
    res = pd.concat(tables, ignore_index=True)
    res.to_csv(out / ("mld_side.csv" if a.mld_only else "mld_comparison.csv"), index=False)
    inputs = {"panel": panel_path, "mld": MLD, "mld_provenance": MLD_PROV, "centers": centers_path}
    if not a.mld_only:
        inputs["band_cycle"] = band_path
    c.write_provenance(out / "mld.provenance.csv", inputs, {**counts, "mld_only": a.mld_only}, t0)
    print(res[res["unit"] == "band"].to_string(index=False))
    for k, v in counts.items():
        print(f"  {k}: {v}")
    print(f"=== done, {time.time() - tick:.0f}s ===")


if __name__ == "__main__":
    main()
