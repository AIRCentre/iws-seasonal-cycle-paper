#!/usr/bin/env python3
"""Detection centers under each candidate rule.

  4d: the method of analysis/hotspots/rank_positive_cells.py, imported from it:
      each H3 cell's confirmed positives against the global rate over reviewed vignettes (exact
      binomial, one-sided), Benjamini-Hochberg, and connected components of the elevated cells.
  annual_mean_corrected: the same grouping on wind-corrected occurrence. Each cell's positives
      against the global corrected rate times its effective acquisitions (exact Poisson, one-sided),
      pooled over the whole span, so no cell is chosen for its timing. The key's name is historical;
      the quantity is corrected occurrence pooled over the span.

cells.csv carries rate_pooled_corrected, positives / effective, for every cell with effective > 0 (zero
positives give zero; no effective gives NaN): the quantity the center test uses, which Fig. 2 maps.

Run on the panel (60S to 60N, usable months); rank_positive_cells.py runs on the whole archive.
Both rules are always computed; config [centers] rule names the baseline. Writes a vignette-to-center
table that robust.py and compare_mld.py read.

    python analysis/seasonal/centers.py --selftest
    python analysis/seasonal/centers.py --run-dir runs/<run>
"""

import argparse
import sys
import time
from pathlib import Path

import h3
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
import detectability as det  # noqa: E402
import occurrence as occ  # noqa: E402
import variants as var  # noqa: E402

sys.path.insert(0, str(c.REPO_ROOT / "analysis" / "hotspots"))
import rank_positive_cells as rpc  # noqa: E402

RULES = ["4d", "annual_mean_corrected"]


def h3_cells(lat, lon, res):
    return np.array([h3.latlng_to_cell(float(a), float(o), res) for a, o in zip(lat, lon)])


def elevated_corrected(k, eff, alpha):
    """Per cell: P(X >= k) for X ~ Poisson(p0 * eff), p0 the global corrected rate; BH q-values. Cells
    with no effective acquisitions cannot be tested and are left out of the family."""
    ok = eff > 0
    p0 = k[ok].sum() / eff[ok].sum()
    p = np.full(len(k), np.nan)
    p[ok] = stats.poisson.sf(k[ok] - 1, p0 * eff[ok])
    q = np.full(len(k), np.nan)
    q[ok] = rpc.bh_fdr(p[ok])
    return p, q, q <= alpha, p0


def pooled_rate(k, eff):
    """Corrected occurrence pooled over the span: positives over effective acquisitions, NaN where a
    cell has no effective acquisition."""
    k, eff = np.asarray(k, float), np.asarray(eff, float)
    return np.divide(k, eff, out=np.full(len(k), np.nan), where=eff > 0)


def components(cells, positives):
    """Connected components (rank_positive_cells.py's flood fill), numbered 1.. by positives, descending."""
    comps = rpc.cluster_cells(set(cells))
    pos = dict(zip(cells, positives))
    comps.sort(key=lambda s: (-sum(pos[x] for x in s), min(s)))
    return {cell: i + 1 for i, comp in enumerate(comps) for cell in comp}


def centers(df, d, cfg, pos="human_positive"):
    """Per rule: the cell table with its test, and each cell's center (NaN when in none)."""
    k = cfg["centers"]
    t = (pd.DataFrame({"cell": df["h3"].to_numpy(), "pos": df[pos].to_numpy(int),
                       "val": df["human_validated"].to_numpy(int), "eff": d, "lat": df["lat"].to_numpy(),
                       "lon": df["lon"].to_numpy()})
         .groupby("cell").agg(positives=("pos", "sum"), validated=("val", "sum"), vignettes=("pos", "size"),
                              effective=("eff", "sum"), lat=("lat", "mean"), lon=("lon", "mean")).reset_index())
    counts_pos = dict(zip(t["cell"], t["positives"]))
    counts_val = dict(zip(t["cell"], t["validated"]))
    test4d, p0_4d = rpc.elevated_cells(counts_pos, counts_val, k["fdr_alpha"])
    t = t.merge(test4d[["cell", "p_value", "q_value", "elevated"]].rename(
        columns={"p_value": "p_4d", "q_value": "q_4d", "elevated": "elevated_4d"}), on="cell", how="left")
    t["elevated_4d"] = t["elevated_4d"].fillna(False).astype(bool)
    p, q, el, p0c = elevated_corrected(t["positives"].to_numpy(float), t["effective"].to_numpy(float), k["fdr_alpha"])
    t["p_annual_mean_corrected"], t["q_annual_mean_corrected"] = p, q
    t["elevated_annual_mean_corrected"] = el
    t["rate_pooled_corrected"] = pooled_rate(t["positives"], t["effective"])
    for rule in RULES:
        hot = t[t[f"elevated_{rule}"]]
        cmap = components(list(hot["cell"]), list(hot["positives"]))
        t[f"center_{rule}"] = t["cell"].map(cmap)
    return t, {"p0_4d": p0_4d, "p0_annual_mean_corrected": p0c}


def summary(t, rule):
    col = f"center_{rule}"
    g = t[t[col].notna()].groupby(col)
    s = g.agg(n_cells=("cell", "size"), positives=("positives", "sum"), validated=("validated", "sum"),
              vignettes=("vignettes", "sum"), effective=("effective", "sum")).reset_index()
    w = t[t[col].notna()].assign(wl=lambda x: x["lat"] * x["positives"])
    s["centroid_lat"] = (w.groupby(col)["wl"].sum() / w.groupby(col)["positives"].sum()).to_numpy()
    s["centroid_lon"] = [rpc.weighted_lon(gg["lon"].to_numpy(float), gg["positives"].to_numpy(float))
                         for _, gg in w.groupby(col)]
    s["corrected_rate"] = s["positives"] / s["effective"]
    return s.rename(columns={col: "center"}).sort_values("center")


def selftest():
    cfg = c.load_config()
    fails = []

    def check(name, got, want, tol=None):
        ok = (np.allclose(got, want, atol=tol, rtol=0) if tol else got == want)
        print(f"  {name}: {'PASS' if ok else 'FAIL'}" + ("" if ok else f" (got {got}, want {want})"))
        if not ok:
            fails.append(name)

    # Corrected test. Cell A: 2 positives over 1 effective; cell B: 0 over 19; cell C: no effective.
    # p0 = 2 / 20 = 0.1. A: X ~ Poisson(0.1), P(X >= 2) = 1 - e^-0.1 (1 + 0.1) = 1 - 0.9048374 * 1.1
    # = 0.0046788. B: P(X >= 0) = 1. BH over the two: q_A = 0.0046788 * 2 = 0.0093576, q_B = 1.
    # A is elevated at 0.05, B is not, C is not tested.
    p, q, el, p0 = elevated_corrected(np.array([2.0, 0.0, 0.0]), np.array([1.0, 19.0, 0.0]), 0.05)
    check("corrected p", [p0, p[0], p[1]], [0.1, 0.0046788, 1.0], tol=1e-6)
    check("corrected q", [q[0], q[1]], [0.0093576, 1.0], tol=1e-6)
    check("corrected elevated", list(el), [True, False, False])
    # Pooled rate on the same cells: A 2 / 1 = 2, B 0 / 19 = 0 (a value), C no effective: NaN.
    r = pooled_rate([2, 0, 0], [1.0, 19.0, 0.0])
    check("pooled rate", [r[0], r[1], float(np.isnan(r[2]))], [2.0, 0.0, 1.0], tol=1e-12)
    # Components: a cell and its neighbour form one center; a cell far away is another. The far one
    # holds more positives, so it is center 1.
    a = h3.latlng_to_cell(0.0, 0.0, 2)
    b = sorted(set(h3.grid_disk(a, 1)) - {a})[0]
    far = h3.latlng_to_cell(40.0, -30.0, 2)
    m = components([a, b, far], [3, 3, 10])
    check("components", (m[far], m[a], m[b]), (1, 2, 2))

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
    out = a.run_dir / "centers"
    out.mkdir(parents=True, exist_ok=True)

    panel = pd.read_csv(panel_path, dtype={"esa_id": str, "date": str, "ym": str})
    cfg = var.resolve_years(cfg, panel)
    df, sel = var.select_panel(panel, cfg)
    del panel
    df = det.prepare(df, cfg)
    d = occ.attach_d(df, pd.read_csv(d_path), cfg)
    df["h3"] = h3_cells(df["lat"], df["lon"], cfg["centers"]["h3_res"])
    t, p0 = centers(df, d, cfg)
    t.to_csv(out / "cells.csv", index=False)
    counts = {**sel, "n_panel": len(df), "cells": len(t), **p0,
              "cells_with_rate": int(t["rate_pooled_corrected"].notna().sum()),
              "cells_rate_zero": int((t["rate_pooled_corrected"] == 0).sum())}
    for rule in RULES:
        s = summary(t, rule)
        s.to_csv(out / f"centers_{rule}.csv", index=False)
        counts[f"centers_{rule}"] = len(s)
        counts[f"cells_elevated_{rule}"] = int(t[f"elevated_{rule}"].sum())
        counts[f"positives_in_centers_{rule}"] = int(s["positives"].sum())
    vc = df[["esa_id", "h3"]].merge(t[["cell"] + [f"center_{r}" for r in RULES]], left_on="h3", right_on="cell",
                                    how="left").drop(columns=["h3", "cell"])
    if len(vc) != len(df):
        raise ValueError("the vignette-to-center table lost or gained rows")
    vc.to_csv(out / "vignette_center.csv.gz", index=False)
    c.write_provenance(out / "centers.provenance.csv", {"panel": panel_path, "detectability": d_path}, counts, t0)
    for k, v in counts.items():
        print(f"  {k}: {v}")
    print(f"=== done, {time.time() - tick:.0f}s ===")


if __name__ == "__main__":
    main()
