#!/usr/bin/env python3
"""Detectability d(U10), the control for wind.

In each wind bin, d = O/E. O is the confirmed positives among the bin's vignettes. E is what they
would hold if wind made no difference.

  one_pass: E sums, over the bin's vignettes, the positive rate of each one's own cell
      and calendar month, all years pooled.
  joint: the cell-month rates and d are fitted together, as the
      Poisson model O ~ rate(cell-month) x d(bin), by alternating the two ratios until they settle.
      Each cell-month's rate is then taken over its effective acquisitions, not its raw count,
      which removes the flattening the synthetic wind case showed.

Both put d on the same scale: E sums to O over each set of curves that share cell-months.

    python analysis/seasonal/detectability.py --selftest
    python analysis/seasonal/detectability.py --run-dir runs/<run>
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
import variants as var  # noqa: E402

CURVE_KEYS = {"region_subswath": ["region", "subswath"], "global": [],
              "region_subswath_azimuth": ["region", "subswath", "azimuth_class"],
              # rain controlled as wind is: d by wind
              # bin and rain class, rain above the threshold or not; rain.py adds the class
              "region_subswath_rain": ["region", "subswath", "rain_class"]}


def wind_speed(panel, cfg):
    """The wind a run bins on, and the per-version offsets removed (empty for ECMWF)."""
    field = cfg["wind"]["field"]
    if field == "ecmwf":
        return panel["oswEcmwfWindSpeed"].to_numpy(float), {}
    if field == "sar_offset_removed":
        diff = panel["oswWindSpeed"] - panel["oswEcmwfWindSpeed"]
        if diff.isna().any():
            raise ValueError("SAR wind missing; select_panel drops those vignettes first")
        off = diff.groupby(panel["ipf"]).mean()
        return (panel["oswWindSpeed"] - panel["ipf"].map(off)).to_numpy(float), off.to_dict()
    raise ValueError(f"unknown wind field {field}")


def datatake(esa_id):
    """Platform, absolute orbit and datatake id: s1a-wv2-slc-vv-<start>-<stop>-061636-07b338-046."""
    p = esa_id.str.split("-", expand=True)
    return p[0] + "-" + p[6] + "-" + p[7]


def bearing(lat1, lon1, lat2, lon2):
    """Initial great-circle bearing, degrees clockwise from north."""
    f1, f2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    y = np.sin(dl) * np.cos(f2)
    x = np.cos(f1) * np.sin(f2) - np.sin(f1) * np.cos(f2) * np.cos(dl)
    return np.degrees(np.arctan2(y, x)) % 360


def look_azimuth(df):
    """Radar look direction per vignette: the ground-track heading plus 90 degrees (Sentinel-1 looks
    right). The heading is the bearing from each imagette to the next one of the same sub-swath in
    its datatake (the last takes its predecessor's). A datatake with one imagette in a sub-swath has
    no heading: NaN, for the caller to drop and count. Also returns the signed angle from the
    heading to the vector WV1 -> next WV2, which must be positive (to the right) if the look side
    is right, since WV2 lies farther from the track."""
    t = df[["esa_id", "lat", "lon", "subswath"]].copy()
    t["dt"] = datatake(t["esa_id"])
    t["time"] = t["esa_id"].str.split("-").str[4]
    t = t.sort_values(["dt", "subswath", "time"])
    nxt = t.groupby(["dt", "subswath"])[["lat", "lon"]].shift(-1)
    prv = t.groupby(["dt", "subswath"])[["lat", "lon"]].shift(1)
    fwd = bearing(t["lat"], t["lon"], nxt["lat"], nxt["lon"])
    back = bearing(prv["lat"], prv["lon"], t["lat"], t["lon"])
    head = np.where(nxt["lat"].notna(), fwd, back)
    look = pd.Series((head + 90) % 360, index=t.index).reindex(df.index)
    # side check on the interleaved sequence: WV1 followed directly by WV2 in the same datatake
    s = t.sort_values(["dt", "time"])
    nx = s.groupby("dt")[["lat", "lon", "subswath"]].shift(-1)
    pair = (s["subswath"] == "WV1") & (nx["subswath"] == "WV2")
    h = pd.Series(head, index=t.index).reindex(s.index)
    cross = bearing(s["lat"], s["lon"], nx["lat"], nx["lon"])
    side = ((cross - h + 180) % 360 - 180)[pair & h.notna()]
    return look.to_numpy(), side.to_numpy()


def relative_azimuth(wind_dir, look):
    """Angle from the radar look direction to the direction the wind comes from, 0-180 degrees
    (folded): 0 is the radar looking into the wind, upwind; 180 downwind.
    It rests on oswEcmwfWindDirection being the from-direction. The OSW specification states the
    meteorological convention for its wind estimates, not for this variable by name; on the panel
    WV2's NRCS is 0.6 to 0.9 dB higher at 0-45 than at 135-180, as upwind should be, and WV1's is
    0.1 to 0.3 dB lower. Were it the to-direction, upwind and downwind would swap."""
    return np.abs((np.asarray(wind_dir) - np.asarray(look) + 180) % 360 - 180)


def prepare(panel, cfg):
    """Columns d needs, added once so the run and the synthetic suite share them."""
    k = cfg["detectability"]
    cell = k["expectation_cell_deg"]
    out = panel.copy()
    # left-closed like the bands, so -15.0 falls in the tropical band -15to0 and 15.0 does not
    t = k["tropics_abs_lat"]
    out["region"] = np.where((out["lat"] >= -t) & (out["lat"] < t), "tropics", "extratropics")
    u, _ = wind_speed(out, cfg)
    # winds from pool_from_ms up share one bin: a positive alone in a sparse
    # high-wind bin gave the joint fit no finite maximum
    top = int(np.floor(k["pool_from_ms"] / k["wind_bin_width"]))
    out["wind_bin"] = np.minimum(np.floor(u / k["wind_bin_width"]).astype(int), top)
    # cells by their south-west corner, split at the region edge so that no cell spans two regions
    # (a 10-degree cell from 10 to 20 holds 15); ids are integers so the groupbys stay cheap
    out["cell"] = ((np.floor(out["lat"] / cell).astype(int) * 1000 + np.floor(out["lon"] / cell).astype(int)) * 2
                   + (out["region"] == "tropics").astype(int))
    if "azimuth_class" in CURVE_KEYS[k["curves"]] and "azimuth_class" not in out:
        raise ValueError("azimuth curves need an azimuth_class column; sensitivity.py adds it")
    if "rain_class" in CURVE_KEYS[k["curves"]] and "rain_class" not in out:
        raise ValueError("rain curves need a rain_class column; rain.py adds it")
    return out


def expected(df, pos, w=None):
    """Each vignette's expectation: its cell-month's positive rate, all years pooled."""
    w = np.ones(len(df)) if w is None else w
    g = pd.DataFrame({"cell": df["cell"].to_numpy(), "m": df["cal_month"].to_numpy(),
                      "o": w * df[pos].to_numpy(), "w": w}).groupby(["cell", "m"])
    return (g["o"].transform("sum") / g["w"].transform("sum")).fillna(0.0).to_numpy()


def merge_empty_bins(t, curve):
    """E = 0 means every vignette in the bin sits in a cell-month without
    positives, so O = 0 too and d is 0/0. Such a bin is pooled into the nearest lower-wind bin of
    its curve with E > 0; its O and E are zero, so the receiving bin is unchanged and the empty bin
    takes its d."""
    empty = t["E"] == 0
    if (t.loc[empty, "O"] > 0).any():
        raise ValueError("a wind bin has positives but E = 0, which the definition of E rules out")
    t = t.sort_values(curve + ["wind_bin"]).copy()
    t["merged_into"] = t["wind_bin"].where(~empty)
    fill = t.groupby(curve)["merged_into"].ffill() if curve else t["merged_into"].ffill()
    if fill[empty].isna().any():
        raise ValueError("an empty wind bin has no lower bin with E > 0 to merge into")
    t["merged_into"] = fill.astype(int)
    src = t.set_index(curve + ["wind_bin"])["d"]
    t["d"] = src.reindex(pd.MultiIndex.from_frame(t[curve + ["merged_into"]]) if curve
                         else t["merged_into"]).to_numpy()
    return t.reset_index(drop=True)


def joint_fit(cm, b, o, w, scale_group, tol, max_iter):
    """Poisson O ~ lam[cm] * d[b] by alternating ratios (each step maximises the likelihood in one
    factor given the other). cm and b are integer codes; w are vignette weights (1, or bootstrap
    counts); scale_group gives each cell-month the set of curves it is tied to. Within a group the
    product lam * d is identified and the split is not, so lam is scaled to sum to O over the
    group's vignettes, as one_pass's E does. Returns d per bin, lam per cell-month, iterations."""
    C, B = cm.max() + 1, b.max() + 1
    Ocm = np.bincount(cm, weights=w * o, minlength=C)
    Ob = np.bincount(b, weights=w * o, minlength=B)
    lam = Ocm / np.bincount(cm, weights=w, minlength=C).clip(1e-300)
    d = np.ones(B)
    for it in range(1, max_iter + 1):
        Eb = np.bincount(b, weights=w * lam[cm], minlength=B)
        d_new = np.divide(Ob, Eb, out=np.zeros(B), where=Eb > 0)
        eff = np.bincount(cm, weights=w * d_new[b], minlength=C)
        lam = np.divide(Ocm, eff, out=np.zeros(C), where=eff > 0)
        moved = np.abs(d_new - d).max() / max(d_new.max(), 1e-300)
        d = d_new
        if moved < tol:
            break
    else:
        raise RuntimeError(f"joint fit did not settle in {max_iter} iterations (last move {moved:.2e})")
    # scale: within each group, sum over vignettes of lam = O
    G = scale_group.max() + 1
    lam_sum = np.bincount(scale_group[cm], weights=w * lam[cm], minlength=G)
    o_sum = np.bincount(scale_group[cm], weights=w * o, minlength=G)
    f = np.divide(o_sum, lam_sum, out=np.ones(G), where=lam_sum > 0)
    lam = lam * f[scale_group]
    return lam, it


def estimate_d(df, cfg, pos="human_positive", w=None):
    k = cfg["detectability"]
    curve = CURVE_KEYS[k["curves"]]
    keys = curve + ["wind_bin"]
    if df[keys].isna().any().any():
        raise ValueError("a vignette lacks a curve key or wind bin")
    w = np.ones(len(df)) if w is None else np.asarray(w, float)
    o = df[pos].to_numpy().astype(float)
    if k["estimator"] == "one_pass":
        E, iters = w * expected(df, pos, w), 0
    elif k["estimator"] == "joint":
        b = df.groupby(keys, sort=True).ngroup().to_numpy()
        cmg = df.groupby(["cell", "cal_month"], sort=True)
        cm = cmg.ngroup().to_numpy()
        # cell-months tie curves together through shared cells; region is the only curve key a cell
        # cannot span (prepare splits the cells at the region edge)
        if "region" in curve:
            reg = cmg["region"].first()
            if (cmg["region"].nunique() > 1).any():
                raise ValueError("a cell-month spans two regions; the scale groups are wrong")
            scale_group = pd.factorize(reg)[0]
        else:
            scale_group = np.zeros(cm.max() + 1, int)
        lam, iters = joint_fit(cm, b, o, w, scale_group, k["joint_tol"], k["joint_max_iter"])
        E = w * lam[cm]
    else:
        raise ValueError(f"unknown d estimator {k['estimator']}")
    t = (pd.DataFrame({**{kk: df[kk].to_numpy() for kk in keys}, "n": w, "O": w * o, "E": E})
         .groupby(keys).agg(n=("n", "sum"), O=("O", "sum"), E=("E", "sum")).reset_index())
    t["d"] = np.where(t["E"] > 0, t["O"] / t["E"].where(t["E"] > 0), np.nan)
    t = merge_empty_bins(t, curve)
    if k["scale"] == "max1":
        t["d"] = t["d"] / (t.groupby(curve)["d"].transform("max") if curve else t["d"].max())
    elif k["scale"] != "OE":
        raise ValueError(f"unknown d scale {k['scale']}")
    t.attrs["iterations"] = iters
    return t


def bootstrap_weights(df, B, rng):
    """B weight vectors, resampling datatakes with replacement: each vignette weighs as many times
    as its datatake is drawn."""
    codes, uniq = pd.factorize(datatake(df["esa_id"]))
    for _ in range(B):
        draws = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        yield draws[codes].astype(float)


def selftest():
    cfg = c.load_config()
    fails = []

    def check(name, got, want, tol=None):
        ok = (np.allclose(got, want, atol=tol, rtol=0) if tol else got == want)
        print(f"  {name}: {'PASS' if ok else 'FAIL'}" + ("" if ok else f" (got {got}, want {want})"))
        if not ok:
            fails.append(name)

    p = pd.DataFrame({"lat": [2.0, -15.0, -20.0, 59.9], "lon": [3.0, -0.5, 7.0, 179.0],
                      "oswEcmwfWindSpeed": [0.2, 5.0, 5.99, 12.0]})
    q = prepare(p, cfg)
    # -15 <= lat < 15 is tropics; bins floor(U): 0, 5, 5, 12; corner = floor(lat/5)*1000 + floor(lon/5):
    # 0*1000 + 0 = 0; -3*1000 - 1 = -3001; -4*1000 + 1 = -3999; 11*1000 + 35 = 11035; cell = corner * 2
    # + tropics: 1, -6001, -7998, 22070
    check("region", list(q["region"]), ["tropics", "tropics", "extratropics", "extratropics"])
    check("wind bin", list(q["wind_bin"]), [0, 5, 5, 12])
    check("cell", list(q["cell"]), [1, -6001, -7998, 22070])
    # 10 degrees: lat 12 and 17 share the corner 1*1000 + 0 = 1000 but not the region: 2001 and 2000;
    # lat 11 and 14 are both tropical: 2001, 2001.
    q10 = prepare(pd.DataFrame({"lat": [12.0, 17.0, 11.0, 14.0], "lon": 3.0, "oswEcmwfWindSpeed": 5.0}),
                  var.apply(cfg, {"detectability.expectation_cell_deg": 10}))
    check("10-degree cell split at the region edge", list(q10["cell"]), [2001, 2000, 2001, 2001])
    # SAR wind, offsets per version: version a has SAR - ECMWF of +1 and +3 (mean 2), version b of
    # -1. SAR 7, 9 at a -> 5, 7; SAR 4 at b -> 5.
    s = pd.DataFrame({"ipf": ["a", "a", "b"], "oswWindSpeed": [7.0, 9.0, 4.0], "oswEcmwfWindSpeed": [6.0, 6.0, 5.0]})
    u, off = wind_speed(s, var.apply(cfg, {"wind.field": "sar_offset_removed"}))
    check("SAR wind, offsets removed", (list(u), off), ([5.0, 7.0, 5.0], {"a": 2.0, "b": -1.0}))

    # One curve (tropics, WV1). Cell-month A: 4 vignettes, 2 positives, rate 0.5. Cell-month B: 4
    # vignettes, 0 positives, rate 0. Bin 3 holds A's two positives and B's first two vignettes:
    # O = 2, E = 0.5 + 0.5 + 0 + 0 = 1, d = 2. Bin 8 holds A's two negatives: O = 0, E = 1, d = 0.
    # Bin 15 holds B's last two: O = 0, E = 0, so it is merged into bin 8, the nearest lower bin
    # with E > 0, and takes d = 0.
    t = pd.DataFrame({"region": "tropics", "subswath": "WV1", "cell": [1] * 4 + [2] * 4, "cal_month": 1,
                      "wind_bin": [3, 3, 8, 8, 3, 3, 15, 15],
                      "human_positive": [True, True, False, False, False, False, False, False]})
    d = estimate_d(t, cfg).set_index("wind_bin")
    check("O", list(d["O"]), [2, 0, 0])
    check("E", list(d["E"]), [1.0, 1.0, 0.0])
    check("d", list(d["d"]), [2.0, 0.0, 0.0])
    check("merged into", list(d["merged_into"]), [3, 8, 8])
    # Scaled to a maximum of 1: 2 -> 1, 0 -> 0
    m1 = estimate_d(t, var.apply(cfg, {"detectability.scale": "max1"})).set_index("wind_bin")
    check("d max1", list(m1["d"]), [1.0, 0.0, 0.0])
    # A bin with a positive and E = 0 contradicts the definition of E, and must refuse
    bad = pd.DataFrame({"region": "tropics", "subswath": "WV1", "wind_bin": [3, 4], "O": [1, 1],
                        "E": [1.0, 0.0], "d": [1.0, np.nan]})
    try:
        merge_empty_bins(bad, ["region", "subswath"])
        check("refuses O > 0 with E = 0", "no error", "ValueError")
    except ValueError:
        check("refuses O > 0 with E = 0", "ValueError", "ValueError")

    # The flattening, worked out. Cell-months A and B, wind bins 1 and 2. True rates 0.2 (A) and 0.4
    # (B), true d 1 and 0.5. A is mostly windy (10 vignettes in bin 1, 30 in bin 2), B mostly calm
    # (30 and 10). Expected positives, exactly integers: A1 = 10*0.2*1 = 2, A2 = 30*0.2*0.5 = 3,
    # B1 = 30*0.4*1 = 12, B2 = 10*0.4*0.5 = 2.
    # One pass: rate A = 5/40 = 0.125, B = 14/40 = 0.35. E1 = 10*0.125 + 30*0.35 = 11.75, O1 = 14,
    # d1 = 1.1914894; E2 = 30*0.125 + 10*0.35 = 7.25, O2 = 5, d2 = 0.6896552. d2/d1 = 0.579, not 0.5.
    # Joint: the model fits exactly, so lam = (0.2, 0.4) c and d = (1, 0.5) / c. The scale: sum of lam
    # over vignettes = 40*0.2c + 40*0.4c = 24c = O = 19, c = 19/24. d1 = 24/19 = 1.2631579,
    # d2 = 12/19 = 0.6315789; d2/d1 = 0.5 exactly.
    rows = [("A", 1, 10, 2), ("A", 2, 30, 3), ("B", 1, 30, 12), ("B", 2, 10, 2)]
    v = pd.DataFrame([{"region": "tropics", "subswath": "WV1", "cell": 1 if cm == "A" else 2, "cal_month": 3,
                       "wind_bin": wb, "human_positive": i < k} for cm, wb, n, k in rows for i in range(n)])
    one = estimate_d(v, var.apply(cfg, {"detectability.estimator": "one_pass"})).set_index("wind_bin")
    check("one pass d (flattened)", list(one["d"]), [1.1914894, 0.6896552], tol=1e-6)
    jt = estimate_d(v, var.apply(cfg, {"detectability.estimator": "joint"})).set_index("wind_bin")
    check("joint d", list(jt["d"]), [1.2631579, 0.6315789], tol=1e-6)
    check("joint E sums to O", jt["E"].sum(), 19.0, tol=1e-6)
    # Pooling. Winds 11.99, 12 and 28 m/s: bins 11, 12, 12.
    pw = prepare(pd.DataFrame({"lat": 2.0, "lon": 3.0, "oswEcmwfWindSpeed": [11.99, 12.0, 28.0]}), cfg)
    check("winds from 12 m/s pooled", list(pw["wind_bin"]), [11, 12, 12])
    # High-wind pooling in miniature. Cell-month A: 9 vignettes at 5 m/s, no positive, and 1 at 28 m/s,
    # positive. Unpooled, that positive is alone in its bin: lam_A -> 0 and d(28) -> infinity. Pooled,
    # it shares bin 12 with cell-month B's 10 vignettes at 13 m/s (1 positive); B also has 90 at 5 m/s
    # (9 positives). Exposures are 9:1 in both cell-months, so the fit is the independence fit of the
    # counts [[0, 1], [9, 1]]: lam_A = lam_B = c, d5 = 1/(11c), d12 = 2/(11c). Scale: 110 vignettes
    # x c = 11 positives, c = 0.1, so d5 = 1/1.1 = 0.9090909 and d12 = 2/1.1 = 1.8181818.
    pj = pd.DataFrame([{"lat": 2.0, "lon": lon, "subswath": "WV1", "cal_month": 1, "oswEcmwfWindSpeed": u,
                        "human_positive": i < k} for lon, u, n, k in [(3.0, 5.0, 9, 0), (3.0, 28.0, 1, 1),
                                                                       (8.0, 5.0, 90, 9), (8.0, 13.0, 10, 1)]
                       for i in range(n)])
    dj = estimate_d(prepare(pj, cfg), cfg).set_index("wind_bin")
    check("pooled joint d", (list(dj.index), list(np.round(dj["d"], 7))), ([5, 12], [0.9090909, 1.8181818]))
    # Bootstrap weights of 2 on every vignette double O and E and leave d unchanged
    jw = estimate_d(v, var.apply(cfg, {"detectability.estimator": "joint"}), w=np.full(len(v), 2.0)).set_index("wind_bin")
    check("weights double O, keep d", (list(jw["O"]), list(np.round(jw["d"], 7))), ([28.0, 10.0], [1.2631579, 0.6315789]))

    # Geometry. Due north along a meridian: bearing 0; due east on the equator: 90.
    check("bearing", list(np.round(bearing(np.array([0.0, 0.0]), np.array([0.0, 0.0]),
                                           np.array([1.0, 0.0]), np.array([0.0, 1.0])), 9)), [0.0, 90.0])
    # Look 90 (east), wind from 100: 10 degrees, upwind. Wind from 280: 190, the short way 170,
    # downwind. Wind from 0: 90. Wind from 225: 135.
    check("relative azimuth", list(relative_azimuth([100, 280, 0, 225], [90, 90, 90, 90])), [10, 170, 90, 135])
    # A datatake flying north along 0E: WV1 at 0E, WV2 at 1E (right of a northbound track). Imagettes
    # in time order WV1 lat 0, WV2 lat 0.5, WV1 lat 1, WV2 lat 1.5. Heading 0 for all, look 90.
    # The WV1 -> WV2 vectors point north-east, to the right: positive side angles.
    ids = [f"s1a-{sw}-slc-vv-2024010{i}t000000-x-000001-aaaaaa-00{i}" for i, sw in enumerate(["wv1", "wv2", "wv1", "wv2"])]
    g = pd.DataFrame({"esa_id": ids, "lat": [0.0, 0.5, 1.0, 1.5], "lon": [0.0, 1.0, 0.0, 1.0],
                      "subswath": ["WV1", "WV2", "WV1", "WV2"]})
    look, side = look_azimuth(g)
    check("look azimuth", list(np.round(look, 6)), [90.0, 90.0, 90.0, 90.0])
    check("WV2 to the right", bool((side > 0).all()) and len(side) == 2, True)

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
    c.require(panel_path)
    t0, tick = c.utc_now(), time.time()
    out = a.run_dir / "detectability"
    out.mkdir(parents=True, exist_ok=True)

    panel = pd.read_csv(panel_path, dtype={"esa_id": str, "date": str, "ym": str})
    cfg = var.resolve_years(cfg, panel)
    df, sel = var.select_panel(panel, cfg)
    del panel
    df = prepare(df, cfg)
    d = estimate_d(df, cfg)
    merged = d[d["E"] == 0]
    d.to_csv(out / "detectability.csv", index=False)
    counts = {**sel, "n_panel": len(df), "n_bins": len(d), "n_bins_E0_merged": len(merged),
              "n_vignettes_E0_merged": int(merged["n"].sum()),
              "min_wind_bin_E0": int(merged["wind_bin"].min()) if len(merged) else -1,
              "O_total": int(d["O"].sum()), "joint_iterations": d.attrs["iterations"]}
    c.write_provenance(out / "detectability.provenance.csv", {"panel": panel_path}, counts, t0)
    print(d.to_string(index=False))
    for k, v in counts.items():
        print(f"  {k}: {v:,}")
    print(f"=== done, {time.time() - tick:.0f}s ===")


if __name__ == "__main__":
    main()
