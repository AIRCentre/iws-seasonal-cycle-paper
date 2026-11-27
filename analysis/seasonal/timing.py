#!/usr/bin/env python3
"""Timing by place.

Per H3 cell (resolution 2): the cycle of corrected occurrence (positives over stratum-adjusted
effective acquisitions per year-month, no year-month dropped for a missing stratum; the mean over
years per calendar month; the annual harmonic), its month of maximum and amplitude, and the
shuffle-form test with Benjamini-Hochberg q-values across the tested cells. Every cell with at
least a candidate minimum of positives is tabulated; it is mapped only when its annual term also
passes BH at q <= fdr_alpha.

Regions by their cycle (clustering) are not built here.

    python analysis/seasonal/timing.py --selftest
    python analysis/seasonal/timing.py --run-dir runs/<run>
"""

import argparse
import sys
import time
from pathlib import Path

import h3
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import centers as cen  # noqa: E402
import common as c  # noqa: E402
import detectability as det  # noqa: E402
import occurrence as occ  # noqa: E402
import robust as rb  # noqa: E402
import variants as var  # noqa: E402


def candidate_minimums(cfg):
    vals = {cfg["timing"]["min_positives"]}
    for _, choice, s in var.variant_list(cfg):
        if "timing.min_positives" in s:
            vals.add(s["timing.min_positives"])
    return sorted(vals)


def cell_timing(df, d, cfg, rng, pos="human_positive"):
    """One row per cell with at least the smallest candidate minimum of positives."""
    lo = min(candidate_minimums(cfg))
    npos = df.groupby("h3")[pos].sum()
    keep = npos[npos >= lo].index
    sub = df[df["h3"].isin(keep)].reset_index(drop=True)
    dd = d[df["h3"].isin(keep).to_numpy()]
    # Per place, with the band estimator. The cells are chosen by their positives, so they take the
    # band factors of the whole panel.
    fac = rb.stratum_effects(df, d, cfg, pos)
    rates, comb, s, h, counts = rb.band_cycle(sub, dd, cfg, pos, group="h3", estimator="exposure_weighted",
                                              factors=(fac[0][df["h3"].isin(keep).to_numpy()], fac[1]))
    n = cfg["robust"]["null_draws"]
    mny = cfg["occurrence"]["min_years_per_month"]
    tests = []
    for cell in h["h3"]:
        _, Y = rb.year_matrix(comb, cell, "h3")
        obs, _ = rb.amplitude_from_matrix(Y, mny)
        null, _ = rb.amplitude_from_matrix(rb.shuffle_null(Y, n, rng), mny)
        tests.append((cell, rb.p_upper(obs, null) if np.isfinite(obs) else np.nan))
    t = h.merge(pd.DataFrame(tests, columns=["h3", "shuffle_p"]), on="h3")
    ok = t["shuffle_p"].notna()
    t.loc[ok, "q"] = cen.rpc.bh_fdr(t.loc[ok, "shuffle_p"].to_numpy())
    t["positives"] = t["h3"].map(npos)
    t[["lat", "lon"]] = [h3.cell_to_latlng(x) for x in t["h3"]]
    for m in candidate_minimums(cfg):
        t[f"tabulated_min{m}"] = (t["positives"] >= m) & t["amplitude"].notna()
        t[f"mapped_min{m}"] = t[f"tabulated_min{m}"] & (t["q"] <= cfg["timing"]["fdr_alpha"])
    return t, {**counts, "cells_with_any_positive": int((npos > 0).sum()), f"cells_ge_{lo}": len(keep)}


def selftest():
    # the fixtures' years count from July 2021
    cfg = var.apply(c.load_config(), {"years.first_july": 2021})
    fails = []

    def check(name, got, want):
        ok = got == want
        print(f"  {name}: {'PASS' if ok else 'FAIL'}" + ("" if ok else f" (got {got}, want {want})"))
        if not ok:
            fails.append(name)

    # The baseline minimum is 20 and the timing_min50 variant adds 50
    check("candidate minimums", candidate_minimums(cfg), [20, 50])
    # One cell, three years, four strata, every month: stratum rates 0.01 (1 + 0.5 cos(2 pi (m - 3)/12))
    # from 100 effective acquisitions, as expected counts (non-integer, so the cycle is exact). Cell
    # rate per year-month = that value; amplitude 0.5, phase 3, positives well above 20.
    rows = []
    for y in (2022, 2023, 2024):
        for m in range(1, 13):
            for sw in ("WV1", "WV2"):
                for pdn in ("ascending", "descending"):
                    rows.append(dict(h3="cell", subswath=sw, pass_direction=pdn, cal_year=y, cal_month=m,
                                     n=100, positives=100 * 0.01 * (1 + 0.5 * np.cos(2 * np.pi * (m - 3) / 12)),
                                     effective=100.0))
    r = pd.DataFrame(rows)
    r["rate"] = r["positives"] / r["effective"]
    comb, _ = rb.combine(r, cfg, "h3", "exposure_weighted")
    s, h, _ = rb.cycle(comb, cfg, "h3")
    check("cell harmonic", (round(float(h["amplitude"].iloc[0]), 9), round(float(h["phase"].iloc[0]), 9)), (0.5, 3.0))

    print(f"=== {'all passed' if not fails else str(len(fails)) + ' failed: ' + ', '.join(fails)} ===")
    return not fails


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run-dir", type=Path)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.run_dir is None:
        sys.exit("refusing: --run-dir is required")
    cfg = c.load_config()
    panel_path = a.run_dir / "panel" / "analysis_panel.csv.gz"
    d_path = a.run_dir / "detectability" / "detectability.csv"
    c.require(panel_path, d_path)
    t0, tick = c.utc_now(), time.time()
    out = a.run_dir / "timing"
    out.mkdir(parents=True, exist_ok=True)

    panel = pd.read_csv(panel_path, dtype={"esa_id": str, "date": str, "ym": str})
    cfg = var.resolve_years(cfg, panel)
    df, sel = var.select_panel(panel, cfg)
    del panel
    df = det.prepare(df, cfg)
    d = occ.attach_d(df, pd.read_csv(d_path), cfg)
    df["h3"] = cen.h3_cells(df["lat"], df["lon"], cfg["timing"]["h3_res"])
    t, counts = cell_timing(df, d, cfg, np.random.default_rng(cfg["robust"]["seed"] + 6))
    t.to_csv(out / "cell_timing.csv", index=False)
    for m in candidate_minimums(cfg):
        counts[f"tabulated_min{m}"] = int(t[f"tabulated_min{m}"].sum())
        counts[f"mapped_min{m}"] = int(t[f"mapped_min{m}"].sum())
    counts.update(sel)
    c.write_provenance(out / "timing.provenance.csv", {"panel": panel_path, "detectability": d_path}, counts, t0)
    for k, v in counts.items():
        print(f"  {k}: {v}")
    print(f"=== done, {time.time() - tick:.0f}s ===")


if __name__ == "__main__":
    main()
