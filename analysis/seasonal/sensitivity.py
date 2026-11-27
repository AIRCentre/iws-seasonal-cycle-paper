#!/usr/bin/env python3
"""Sensitivity tests.

Each test recomputes the band cycle on a subset or with a changed input and says whether it holds
against the baseline (robust.holds: the amplitude's interval at holds_level excludes zero, the phase
within phase_tolerance_months). The tests: sub-swath; pass direction in phase; SAR wind; the cycle
within each wind bin, uncorrected; balanced panel; S1A only; relative azimuth; cross-hemisphere
antiphase; misses by band and half-year (by month in the tropics).

    python analysis/seasonal/sensitivity.py --selftest
    python analysis/seasonal/sensitivity.py --run-dir runs/<run>
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
import detectability as det  # noqa: E402
import occurrence as occ  # noqa: E402
import robust as rb  # noqa: E402
import variants as var  # noqa: E402

PAIRS = [("0to15", "-15to0"), ("15to30", "-30to-15"), ("30to45", "-45to-30"), ("45to60", "-60to-45")]


def subset_harmonic(df, d, cfg, pos="human_positive", mask=None):
    """The band harmonic on the rows in mask, with each band's smallest years-per-month."""
    if mask is not None:
        df, d = df[mask].reset_index(drop=True), d[np.asarray(mask)]
    _, _, s, h, _ = rb.band_cycle(df, d, cfg, pos)
    return h


def holds_table(full, sub, cfg, label):
    f = full.set_index("band")
    rows = []
    for _, r in sub.iterrows():
        rows.append({"test": label, "band": r["band"], "amplitude": r.get("amplitude"), "phase": r.get("phase"),
                     "amplitude_se": r.get("amplitude_se"), "n_months": r["n_months"],
                     "phase_gap_to_baseline": float(occ.phase_gap(r.get("phase"), f.loc[r["band"], "phase"])),
                     "holds": rb.holds(f.loc[r["band"]], r, cfg)})
    return pd.DataFrame(rows)


def by_value(df, d, cfg, pos, full, column):
    """holds per value of a column (sub-swath, pass direction)."""
    return pd.concat([holds_table(full, subset_harmonic(df, d, cfg, pos, (df[column] == v).to_numpy()), cfg,
                                  f"{column}={v}") for v in sorted(df[column].unique())], ignore_index=True)


def pass_direction_check(df, d, cfg, pos="human_positive"):
    """Ascending against descending per band. In phase when their phases are within twice the
    tolerance (each within the tolerance of a common phase); a diurnal tidal alias shows as a larger
    gap, up to six months."""
    tol = cfg["robust"]["phase_tolerance_months"]
    h = {v: subset_harmonic(df, d, cfg, pos, (df["pass_direction"] == v).to_numpy()).set_index("band")
         for v in ("ascending", "descending")}
    t = h["ascending"][["amplitude", "phase"]].join(h["descending"][["amplitude", "phase"]], lsuffix="_asc",
                                                    rsuffix="_desc", how="outer")
    t["gap"] = occ.phase_gap(t["phase_asc"], t["phase_desc"])
    t["flagged"] = t["gap"] > 2 * tol
    return t.reset_index()


def cross_hemisphere(h, cfg):
    tol = cfg["robust"]["phase_tolerance_months"]
    p = h.set_index("band")["phase"]
    rows = [{"north": n, "south": s, "gap": float(occ.phase_gap(p.get(n), p.get(s)))} for n, s in PAIRS]
    out = pd.DataFrame(rows)
    out["antiphase"] = out["gap"] >= 6 - tol
    return out


def within_wind_bins(df, cfg, pos, rng):
    """The cycle within each 1 m/s ECMWF bin, uncorrected (d = 1), with the shuffle test."""
    rows, tests = [], []
    # one fit per band at the check's exposure, d = 1; a thin bin alone can separate
    fac = rb.stratum_effects(df, np.ones(len(df)), cfg, pos)
    for b in cfg["sensitivity"]["wind_bins"]:
        m = (np.floor(df["oswEcmwfWindSpeed"] / cfg["detectability"]["wind_bin_width"]) == b).to_numpy()
        sub = df[m].reset_index(drop=True)
        ones = np.ones(len(sub))
        rates, comb, s, h, _ = rb.band_cycle(sub, ones, cfg, pos, factors=(fac[0][m], fac[1]))
        rows.append(h.assign(wind_bin=b, vignettes=len(sub), positives=int(sub[pos].sum())))
        tests.append(rb.robust_tests(rates, cfg, rng, forms=("shuffle",)).assign(wind_bin=b))
    return pd.concat(rows, ignore_index=True).merge(pd.concat(tests, ignore_index=True), on=["band", "wind_bin"])


def variant_harmonic(raw, cfg_v, pos="human_positive"):
    """A variant's band harmonic from the raw panel: selection, d, the estimator."""
    df, sel = var.select_panel(raw, cfg_v)
    df = det.prepare(df, cfg_v)
    d = occ.attach_d(df, det.estimate_d(df, cfg_v, pos=pos), cfg_v)
    return subset_harmonic(df, d, cfg_v, pos), sel


def azimuth_harmonic(raw, cfg, pos="human_positive"):
    """d by wind bin and relative-azimuth class, then the cycle. Vignettes whose datatake gives no
    heading are dropped and counted; the look side is checked from the data before anything is used."""
    look, side = det.look_azimuth(raw)
    right = float((side > 0).mean())
    if right < 0.99:
        raise ValueError(f"only {right:.4f} of WV1 -> WV2 steps lie right of the track; the look side is wrong")
    keep = ~np.isnan(look)
    df = raw[keep].reset_index(drop=True)
    rel = det.relative_azimuth(df["oswEcmwfWindDirection"].to_numpy(), look[keep])
    edges = cfg["sensitivity"]["azimuth_edges"]
    df["azimuth_class"] = np.clip(np.digitize(rel, edges[1:-1]), 0, len(edges) - 2)
    cfg_a = var.apply(cfg, {"detectability.curves": "region_subswath_azimuth"})
    df = det.prepare(df, cfg_a)
    d = occ.attach_d(df, det.estimate_d(df, cfg_a, pos=pos), cfg_a)
    return subset_harmonic(df, d, cfg_a, pos), {"dropped_no_heading": int((~keep).sum()),
                                                "side_right_share": right, "side_pairs": len(side)}


def season_of(band, cal_month, m):
    trop = band.isin(m["tropical_bands"])
    return np.where(trop, "m" + cal_month.astype(str),
                    np.where(cal_month.isin(m["summer_half_months"]), "AprSep", "OctMar"))


def merge_thin_bins(n, reviewed, mergeable, min_reviewed):
    """One group's score bins, in score order, to segments: bins with the same label share one miss
    rate. A mergeable bin with fewer than min_reviewed reviews joins the adjacent mergeable segment whose
    reviewed share is closest to its own; the thinnest goes first, ties to the lower score. Joining on
    the closest share keeps a merge from pooling a sparsely reviewed score range with a densely reviewed
    one, which is how one rate below 0.1 overstated the misses. A thin segment with no
    mergeable neighbour stays as it is. Empty bins take no label (-1)."""
    n, reviewed = np.asarray(n, float), np.asarray(reviewed, float)
    segs = [[i] for i in range(len(n)) if n[i] > 0]
    stuck = set()
    while True:
        thin = [j for j, s in enumerate(segs) if mergeable[s[0]] and reviewed[s].sum() < min_reviewed
                and tuple(s) not in stuck]
        if not thin:
            break
        j = min(thin, key=lambda j: (reviewed[segs[j]].sum(), j))
        share = reviewed[segs[j]].sum() / n[segs[j]].sum()
        nb = [k for k in (j - 1, j + 1) if 0 <= k < len(segs) and mergeable[segs[k][0]]]
        if not nb:
            stuck.add(tuple(segs[j]))
            continue
        k = min(nb, key=lambda k: (abs(reviewed[segs[k]].sum() / n[segs[k]].sum() - share), k))
        lo, hi = min(j, k), max(j, k)
        segs[lo:hi + 1] = [segs[lo] + segs[hi]]
    labels = np.full(len(n), -1)
    for lab, s in enumerate(segs):
        labels[s] = lab
    return labels


def miss_rates(df, d, cfg, pos="human_positive"):
    """Expected misses per vignette: 0 if reviewed; otherwise the confirmed share among reviewed
    vignettes of its score segment, band and season (half-year, or calendar month in the tropics).
    Segments are the score bins of [misses] score_edges, thin ones merged (merge_thin_bins); bins up
    to fine_below may merge, the rest stand alone (fine bins below 0.1).
    Vignettes without a score are left out of this test and counted (data completeness).
    A vignette at d = 0 takes no expected miss: no ISW could have been seen there.
    The table has one row per band, season and segment; its attrs count the d = 0 vignettes and the
    misses they would have carried."""
    if len(d) != len(df):
        raise ValueError("d does not cover the panel row for row")
    m = cfg["misses"]
    has = df["model_confidence"].notna().to_numpy()
    sub = df[has].reset_index(drop=True)
    edges = np.asarray(m["score_edges"], float)
    nb = len(edges) - 1
    b = np.clip(np.digitize(sub["model_confidence"], edges[1:-1]), 0, nb - 1)
    mergeable = edges[1:] <= m["fine_below"]
    rev = sub["human_validated"].to_numpy(bool)
    key = pd.DataFrame({"band": sub["band"].to_numpy(), "season": season_of(sub["band"], sub["cal_month"], m),
                        "bin": b})
    t = (key.assign(n=1, reviewed=rev, positives=rev & sub[pos].to_numpy(bool))
         .groupby(["band", "season", "bin"])[["n", "reviewed", "positives"]].sum().reset_index())
    seg = []
    for (band, season), g in t.groupby(["band", "season"], sort=True):
        n_, r_ = np.zeros(nb), np.zeros(nb)
        n_[g["bin"]], r_[g["bin"]] = g["n"], g["reviewed"]
        lab = merge_thin_bins(n_, r_, mergeable, m["min_reviewed"])
        seg.append(g.assign(segment=lab[g["bin"].to_numpy()]))
    t = pd.concat(seg, ignore_index=True)
    keys = ["band", "season", "segment"]
    table = t.groupby(keys).agg(bin_lo=("bin", "min"), bin_hi=("bin", "max"), bins=("bin", "size"), n=("n", "sum"),
                                reviewed=("reviewed", "sum"), positives=("positives", "sum")).reset_index()
    table["score_lo"], table["score_hi"] = edges[table["bin_lo"]], edges[table["bin_hi"] + 1]
    table["miss_rate"] = table["positives"] / table["reviewed"].where(table["reviewed"] > 0)
    # a left merge keeps the left frame's row order
    key["segment"] = key.merge(t[["band", "season", "bin", "segment"]], on=["band", "season", "bin"],
                               how="left")["segment"].to_numpy()
    rate = key.merge(table[keys + ["miss_rate"]], on=keys, how="left")["miss_rate"].to_numpy()
    unrev_no_rate = int((~rev & np.isnan(rate)).sum())
    if unrev_no_rate:
        raise ValueError(f"{unrev_no_rate} unreviewed vignettes fall in a score segment, band and season with no review")
    extra = np.where(rev, 0.0, rate)
    d0 = (np.asarray(d, float)[has] == 0) & ~rev
    removed = float(extra[d0].sum())
    extra = np.where(d0, 0.0, extra)
    em = key[keys].assign(e=extra).groupby(keys)["e"].sum()
    table["expected_misses"] = em.reindex(pd.MultiIndex.from_frame(table[keys])).fillna(0.0).to_numpy()
    table.attrs.update(d0_unreviewed=int(d0.sum()), d0_misses_removed=removed)
    return sub, has, extra, table


def score_match(sub, cfg, floor=1e-12):
    """Per score bin of [misses] score_edges below fine_below, pooled over bands and seasons: do the
    reviewed and unreviewed vignettes sit at the same scores? Compared on log10 of the score (floored,
    for the one score of exactly 0): means, medians, their difference in decades, and the two-sample
    Kolmogorov-Smirnov distance. Within a bin whose rate rises with the score, reviewed vignettes that
    sit higher make the rate, and so the misses, too high."""
    m = cfg["misses"]
    edges = np.asarray(m["score_edges"], float)
    b = np.clip(np.digitize(sub["model_confidence"], edges[1:-1]), 0, len(edges) - 2)
    ls = np.log10(np.maximum(sub["model_confidence"].to_numpy(float), floor))
    rev = sub["human_validated"].to_numpy(bool)
    pos = sub["human_positive"].to_numpy(bool)
    rows = []
    for i in range(len(edges) - 1):
        if edges[i + 1] > m["fine_below"]:
            continue
        r, u = ls[(b == i) & rev], ls[(b == i) & ~rev]
        row = {"score_lo": edges[i], "score_hi": edges[i + 1], "n": int((b == i).sum()), "reviewed": len(r),
               "positives": int((pos & rev & (b == i)).sum())}
        if len(r) and len(u):
            row.update(rev_mean_log10=r.mean(), unrev_mean_log10=u.mean(), shift_decades=r.mean() - u.mean(),
                       rev_median_log10=np.median(r), unrev_median_log10=np.median(u),
                       ks=stats.ks_2samp(r, u).statistic)
        rows.append(row)
    out = pd.DataFrame(rows)
    out["rate"] = out["positives"] / out["reviewed"].where(out["reviewed"] > 0)
    return out


MISSES_CRITERIA = ("holds", "half_interval", "share_of_range")


def misses_pass(t, cfg):
    """The three pass columns of the misses test, one row per band. "holds" (the baseline)
    is robust.holds on the with-misses harmonic against the baseline, the
    cycle surviving the misses, and the amplitude with the misses keeping at least
    [misses] min_amplitude_ratio of its point value without them (pass_amplitude_ratio, beside it).
    The other two ask whether its amplitude is stable, and are kept beside it."""
    t = t.copy()
    t["amplitude_ratio"] = t["amplitude_with_misses"] / t["amplitude"]
    t["pass_amplitude_ratio"] = t["amplitude_ratio"] >= cfg["misses"]["min_amplitude_ratio"]
    survives = [rb.holds(pd.Series({"phase": r["phase"]}),
                         pd.Series({"amplitude": r["amplitude_with_misses"], "phase": r["phase_with_misses"],
                                    "amplitude_se": r["amplitude_with_misses_se"],
                                    "min_years": r["min_years_with_misses"]}), cfg)
                for _, r in t.iterrows()]
    t["pass_holds"] = np.array(survives, dtype=bool) & t["pass_amplitude_ratio"].to_numpy()
    t["pass_half_interval"] = t["amplitude_change"].abs() < t["amplitude_half"]
    t["pass_share_of_range"] = t["amplitude_change"].abs() < cfg["misses"]["share_of_range"] * t["amplitude"]
    if cfg["misses"]["criterion"] not in MISSES_CRITERIA:
        raise ValueError(f"unknown misses criterion {cfg['misses']['criterion']}")
    t["passes"] = t[f"pass_{cfg['misses']['criterion']}"]
    return t


def misses_test(df, d, cfg, full, pos="human_positive"):
    sub, has, extra, table = miss_rates(df, d, cfg, pos)
    d2 = d[has]
    base = subset_harmonic(sub, d2, cfg, pos).set_index("band")
    rates, _ = rb.stratum_rates(sub, d2, cfg, pos, extra=extra)
    comb, _ = rb.combine(rates, cfg)
    s, h, _ = rb.cycle(comb, cfg)
    h = rb.with_min_years(h, s).set_index("band")
    out = pd.DataFrame({"amplitude": base["amplitude"], "amplitude_half": base["amplitude_half"],
                        "phase": base["phase"], "amplitude_with_misses": h["amplitude"],
                        "amplitude_with_misses_se": h["amplitude_se"],
                        "min_years_with_misses": h["min_years"], "phase_with_misses": h["phase"]})
    out["amplitude_change"] = out["amplitude_with_misses"] - out["amplitude"]
    out["phase_change"] = occ.phase_gap(out["phase_with_misses"], out["phase"])
    out = misses_pass(out, cfg)
    out["expected_misses"] = pd.Series(extra).groupby(sub["band"].to_numpy()).sum()
    out["confirmed"] = sub.groupby("band")[pos].sum()
    return out.reset_index(), table, int((~has).sum())


def selftest():
    cfg = c.load_config()
    fails = []

    def check(name, got, want, tol=None):
        ok = (np.allclose(got, want, atol=tol, rtol=0) if tol else got == want)
        print(f"  {name}: {'PASS' if ok else 'FAIL'}" + ("" if ok else f" (got {got}, want {want})"))
        if not ok:
            fails.append(name)

    # Cross-hemisphere: 30to45 peaks in month 8, -45to-30 in 2: six apart, antiphase. 0to15 in 3 and
    # -15to0 in 4: one apart, not. 15to30 in 1 and -30to-15 in 6: five apart, >= 4.5: antiphase.
    h = pd.DataFrame({"band": ["30to45", "-45to-30", "0to15", "-15to0", "15to30", "-30to-15", "45to60", "-60to-45"],
                      "phase": [8.0, 2.0, 3.0, 4.0, 1.0, 6.0, 7.0, 7.0]})
    x = cross_hemisphere(h, cfg).set_index("north")
    check("cross-hemisphere gaps", list(x["gap"]), [1.0, 5.0, 6.0, 0.0])
    check("cross-hemisphere antiphase", list(x["antiphase"]), [False, True, True, False])

    # Misses. Band 30to45, score range < 0.1, April to September: 4 reviewed, 1 positive: rate 0.25.
    # Two unreviewed there expect 0.25 each. Band 0to15 (tropical), month 5: 2 reviewed, 1 positive:
    # 0.5; one unreviewed expects 0.5. A vignette without a score is left out and counted.
    rows = ([dict(band="30to45", cal_month=6, model_confidence=0.01, human_validated=True, human_positive=i == 0)
             for i in range(4)]
            + [dict(band="30to45", cal_month=7, model_confidence=0.02, human_validated=False, human_positive=False)
               for _ in range(2)]
            + [dict(band="0to15", cal_month=5, model_confidence=0.05, human_validated=True, human_positive=i == 0)
               for i in range(2)]
            + [dict(band="0to15", cal_month=5, model_confidence=0.03, human_validated=False, human_positive=False),
               dict(band="0to15", cal_month=5, model_confidence=np.nan, human_validated=False, human_positive=False)])
    sub, has, extra, table = miss_rates(pd.DataFrame(rows), np.ones(len(rows)), cfg)
    check("misses per vignette", list(extra), [0, 0, 0, 0, 0.25, 0.25, 0, 0, 0.5])
    # The second unreviewed vignette of 30to45 at d = 0 takes no expected miss: 0.25 removed
    d0 = np.ones(len(rows))
    d0[5] = 0.0
    _, _, extra0, table0 = miss_rates(pd.DataFrame(rows), d0, cfg)
    check("no expected miss at d = 0", [list(extra0), table0.attrs["d0_unreviewed"], table0.attrs["d0_misses_removed"]],
          [[0, 0, 0, 0, 0.25, 0, 0, 0, 0.5], 1, 0.25])
    check("misses, unscored left out", int((~has).sum()), 1)
    # Merging. Bins n 50000, 1000, 500, 40; reviewed 1000, 50, 400, 30: shares 0.02, 0.05, 0.8, 0.75.
    # min 100. Thinnest is bin 3 (30); its one neighbour is bin 2: {2, 3}, 430 of 540, share 0.796.
    # Then bin 1 (50): bin 0 is 0.03 away in share, {2, 3} 0.746, so {0, 1}. Labels 0 0 1 1.
    lab = merge_thin_bins([50000, 1000, 500, 40], [1000, 50, 400, 30], [True] * 4, 100)
    check("merge on the closest reviewed share", list(lab), [0, 0, 1, 1])
    # The same with bin 3 not mergeable (from 0.1 up): it stays alone; bin 1 still joins bin 0, and
    # bin 2 (400) is not thin. An empty bin takes no label.
    lab = merge_thin_bins([50000, 1000, 500, 0, 40], [1000, 50, 400, 0, 30], [True] * 4 + [False], 100)
    check("merge, a bin from 0.1 up and an empty bin", list(lab), [0, 0, 1, -1, 2])
    # Fine bins in miss_rates, min_reviewed 2. Band 30to45, January (OctMar). Score 1e-6 (bin 0 to
    # 1e-5): 3 reviewed, 1 positive, 6 unreviewed. Score 5e-5 (1e-5 to 1e-4): 1 reviewed, no positive,
    # 1 unreviewed. Score 0.02: 2 reviewed, 1 positive. The 5e-5 bin (1 review) is thin: shares are
    # 3/9 below it and 2/2 above, and 1/2 its own, so it joins the bin below: 4 reviewed, 1 positive,
    # rate 0.25. The 7 unreviewed expect 0.25 each, 1.75 in all; the 0.02 bin (rate 0.5) has none.
    fm = var.apply(cfg, {"misses.min_reviewed": 2})
    fr = ([dict(score=1e-6, rv=True, p=i == 0) for i in range(3)] + [dict(score=1e-6, rv=False, p=False)] * 6
          + [dict(score=5e-5, rv=True, p=False), dict(score=5e-5, rv=False, p=False)]
          + [dict(score=0.02, rv=True, p=i == 0) for i in range(2)])
    fdf = pd.DataFrame([dict(band="30to45", cal_month=1, model_confidence=r["score"], human_validated=r["rv"],
                             human_positive=r["p"]) for r in fr])
    _, _, fx, ft = miss_rates(fdf, np.ones(len(fdf)), fm)
    unrev = ~fdf["human_validated"].to_numpy()
    check("fine bins, misses", [round(float(fx.sum()), 6), list(np.round(fx[unrev], 6))], [1.75, [0.25] * 7])
    check("fine bins, segments", [list(ft["bins"]), list(ft["miss_rate"]), list(ft["expected_misses"])],
          [[2, 1], [0.25, 0.5], [1.75, 0.0]])
    # Score match. One bin, 0.001 to 0.003: reviewed at 0.001 and 0.001, unreviewed at 0.002.
    # Shift log10(0.001) - log10(0.002) = -0.30103 decades; the samples do not overlap, KS 1.
    sm = score_match(pd.DataFrame({"model_confidence": [0.001, 0.001, 0.002], "human_validated": [True, True, False],
                                   "human_positive": [False] * 3}), cfg).set_index("score_lo").loc[0.001]
    check("score match", [round(float(sm["shift_decades"]), 5), float(sm["ks"])], [-0.30103, 1.0])
    # Pass columns. Baseline amplitude 1.2, half-interval 0.3, phase 6. With misses, 4 years:
    # t(0.95, 3) = 2.353363, so se 0.1 gives 0.2353. A: 0.4, phase 7.4: 0.4 - 0.2353 > 0, 1.4 months:
    # the cycle survives, but 0.4 / 1.2 = 0.3333 < 0.5 (the -60to-45 case): does not hold; change
    # 0.8 > 0.3 and > 0.24: fails both others. B: 0.2: 0.2 - 0.2353 < 0: does not hold; ratio 0.1667;
    # change 1.0: fails both others. C: 1.1, phase 7.6: 1.6 months > 1.5: does not hold; ratio 0.9167;
    # change 0.1 < 0.3 and < 0.24: passes both others. At, below and above the threshold 0.5, phase 6,
    # each well above 0.2353: D 0.6, ratio exactly 0.5 (1.2 is twice 0.6 in binary too): holds. E 0.59,
    # ratio 0.491667: does not hold. F 0.61, ratio 0.508333: holds. D to F change by 0.59 to 0.61, more
    # than 0.3 and 0.24: fail both others.
    mp = misses_pass(pd.DataFrame({"amplitude": [1.2] * 6, "amplitude_half": [0.3] * 6, "phase": [6.0] * 6,
                                   "amplitude_with_misses": [0.4, 0.2, 1.1, 0.6, 0.59, 0.61],
                                   "amplitude_with_misses_se": [0.1] * 6, "min_years_with_misses": [4] * 6,
                                   "phase_with_misses": [7.4, 6.0, 7.6, 6.0, 6.0, 6.0]}).assign(
        amplitude_change=lambda x: x["amplitude_with_misses"] - x["amplitude"]), cfg)
    check("misses amplitude ratio", list(np.round(mp["amplitude_ratio"], 6)),
          [0.333333, 0.166667, 0.916667, 0.5, 0.491667, 0.508333])
    check("misses pass, amplitude ratio", list(mp["pass_amplitude_ratio"]), [False, False, True, True, False, True])
    check("misses pass, holds", list(mp["pass_holds"]), [False, False, False, True, False, True])
    check("misses pass, half-interval", list(mp["pass_half_interval"]), [False, False, True, False, False, False])
    check("misses pass, 20%", list(mp["pass_share_of_range"]), [False, False, True, False, False, False])
    check("misses pass, the configured criterion", list(mp["passes"]), list(mp[f"pass_{cfg['misses']['criterion']}"]))
    # An unreviewed vignette whose group has no review refuses
    try:
        miss_rates(pd.DataFrame([dict(band="30to45", cal_month=1, model_confidence=0.5, human_validated=False,
                                      human_positive=False)]), np.ones(1), cfg)
        check("misses refuses an unreviewed group", "no error", "ValueError")
    except ValueError:
        check("misses refuses an unreviewed group", "ValueError", "ValueError")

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
    out = a.run_dir / "sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg["robust"]["seed"] + 5)
    pos = "human_positive"
    timing = {}

    def lap(name, t):
        timing[name] = round(time.time() - t, 1)
        print(f"  [{name}] {timing[name]}s")

    raw = pd.read_csv(panel_path, dtype={"esa_id": str, "date": str, "ym": str})
    cfg = var.resolve_years(cfg, raw)
    df, sel = var.select_panel(raw, cfg)
    df = det.prepare(df, cfg)
    d = occ.attach_d(df, pd.read_csv(d_path), cfg)
    full = subset_harmonic(df, d, cfg, pos)
    tables, counts = [], {**sel}

    t = time.time()
    tables.append(by_value(df, d, cfg, pos, full, "subswath"))
    tables.append(by_value(df, d, cfg, pos, full, "pass_direction"))
    pd_check = pass_direction_check(df, d, cfg, pos)
    pd_check.to_csv(out / "pass_direction_check.csv", index=False)
    cross_hemisphere(full, cfg).to_csv(out / "cross_hemisphere.csv", index=False)
    lap("subswath, pass direction, hemispheres", t)

    for name, settings in [("wind=sar_offset_removed", {"wind.field": "sar_offset_removed"}),
                           ("panel=balanced", {"panel.balanced": True}),
                           ("platforms=s1a", {"panel.platforms": ["s1a"]})]:
        t = time.time()
        h, s = variant_harmonic(raw, var.apply(cfg, settings), pos)
        tables.append(holds_table(full, h, cfg, name))
        counts.update({f"{name}:{k}": v for k, v in s.items()})
        lap(name, t)

    t = time.time()
    h, s = azimuth_harmonic(raw, cfg, pos)
    tables.append(holds_table(full, h, cfg, "relative_azimuth"))
    counts.update({f"azimuth:{k}": v for k, v in s.items()})
    lap("relative azimuth", t)

    t = time.time()
    wb = within_wind_bins(df, cfg, pos, rng)
    f = full.set_index("band")["phase"]
    wb["phase_gap_to_baseline"] = occ.phase_gap(wb["phase"], wb["band"].map(f))
    wb.to_csv(out / "within_wind_bin.csv", index=False)
    lap("within wind bins", t)

    t = time.time()
    mt, mtable, unscored = misses_test(df, d, cfg, full, pos)
    mt.to_csv(out / "misses.csv", index=False)
    mtable.to_csv(out / "miss_rates.csv", index=False)
    sm = score_match(df[df["model_confidence"].notna()].reset_index(drop=True), cfg)
    sm.to_csv(out / "misses_score_match.csv", index=False)
    counts["misses:segments"] = len(mtable)
    counts["misses:segments_merged"] = int((mtable["bins"] > 1).sum())
    counts["misses:expected_total"] = round(float(mtable["expected_misses"].sum()), 1)
    counts["misses:unscored_left_out"] = unscored
    counts["misses:d0_unreviewed"] = mtable.attrs["d0_unreviewed"]
    counts["misses:d0_misses_removed"] = round(mtable.attrs["d0_misses_removed"], 3)
    lap("misses", t)

    allh = pd.concat(tables, ignore_index=True)
    allh.to_csv(out / "holds.csv", index=False)
    full.to_csv(out / "baseline_harmonic.csv", index=False)
    summary = {"holds_by_test": allh.groupby("test")["holds"].apply(lambda x: f"{int(x.sum())}/{len(x)}").to_dict(),
               "pass_direction_flagged": sorted(pd_check.loc[pd_check["flagged"], "band"]),
               "misses_criterion": cfg["misses"]["criterion"],
               "misses_pass": {k: int(mt[f"pass_{k}"].sum()) for k in MISSES_CRITERIA},
               "misses_min_amplitude_ratio": cfg["misses"]["min_amplitude_ratio"],
               "misses_pass_amplitude_ratio": int(mt["pass_amplitude_ratio"].sum()),
               "runtime_s": timing}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    c.write_provenance(out / "sensitivity.provenance.csv", {"panel": panel_path, "detectability": d_path},
                       {**counts, **{f"runtime_{k}": v for k, v in timing.items()}}, t0)
    print(json.dumps(summary, indent=1, default=float))
    print(f"=== done, {time.time() - tick:.0f}s ===")


if __name__ == "__main__":
    main()
