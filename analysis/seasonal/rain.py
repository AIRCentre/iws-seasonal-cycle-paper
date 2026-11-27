#!/usr/bin/env python3
"""The rain test.

Rain comes from the rain join, which deposit_inputs.py rebuilds from the deposit: IMERG Final V07 co-located with
every clean vignette of the months IMERG Final covers, September 2017 to September 2025, the mean
over about 35 km in the half hour. The join is refused unless it matches its provenance and was
joined to the clean archive behind the panel's wind.

Two tests, at each candidate threshold (0 means any rain, the primary; 1, 3 and 10 mm/h beside it):

  full span (the primary test). Over every panel month IMERG
      covers: the cycle with rain controlled as wind is, d estimated by wind bin and rain class (rain
      above the threshold or not; detectability curves region_subswath_rain), against the primary
      wind-only cycle (d by wind bin) on the same vignettes. Each d is fitted on those vignettes, so
      the two cycles differ only in the rain class. Pass, per band: the rain-controlled
      annual amplitude within the primary's 90% interval ([robust] holds_level, t at the band's
      fewest years per month) and the month of maximum within [robust] phase_tolerance_months. Also
      the rate of positives in rainy against dry vignettes, raw and with place, month and wind held
      by the rain-class fit (O/E per class).
  2024 (the first form, kept beside it). Per band and month of 2024, occurrence with every vignette against
      occurrence without the rainy ones; the band's twelve monthly rates are fitted with the annual
      harmonic directly. The interval is the band's baseline one, from robust/band_harmonic.csv
      (rain_pass), so the stage runs after the robust stage.

A vignette in an IMERG month without a valid rain value is never filled or dropped: the stage
refuses. The primary estimate does not control for rain; this stage reports the test.

    python analysis/seasonal/rain.py --selftest
    python analysis/seasonal/rain.py --run-dir runs/<run>
"""

import argparse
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

sys.path.insert(0, str(c.REPO_ROOT / "figures" / "python"))
import _isw_maps as maps  # noqa: E402  (the content sha the joins record)

DERIVED = c.REPO_ROOT / "data" / "derived"
RAIN = DERIVED / "metadata_rain.csv.gz"
RAIN_PROV = DERIVED / "metadata_rain.provenance.csv"
WIND_PROV = DERIVED / "metadata_wind.provenance.csv"
RAIN_COLS = ["esa_id", "rain_mean", "rain_max", "rain_center", "n_valid", "n_cells", "rain_month_pulled"]
RAIN_CURVES = "region_subswath_rain"


def year_harmonic(df, d, cfg, pos="human_positive", factors=None):
    """Per band: the twelve monthly rates of one year (the band estimator) and their annual harmonic."""
    rates, _ = rb.stratum_rates(df, d, cfg, pos, factors=factors)
    comb, short = rb.combine(rates, cfg)
    rows = []
    for band in sorted(comb["band"].unique()):
        g = comb[comb["band"] == band]
        Y = np.full((1, 12), np.nan)
        Y[0, g["cal_month"].to_numpy() - 1] = g["rate"].to_numpy()
        amp, ph = rb.amplitude_from_matrix(Y, 1)
        rows.append({"band": band, "n_months": int(np.isfinite(Y).sum()), "amplitude": float(amp), "phase": float(ph)})
    return comb, pd.DataFrame(rows), short


def rain_test(df, d, cfg, pos="human_positive", factors=None):
    """factors: the stratum factors of the stage's whole panel, cut to df; fitted on df when not given.
    Every slice takes the same factors, so the comparison holds the strata fixed."""
    k = cfg["rain"]
    f, empty = rb.stratum_effects(df, d, cfg, pos) if factors is None else factors
    comb0, h0, _ = year_harmonic(df, d, cfg, pos, (f, empty))
    monthly, harm = [], []
    for thr in k["thresholds_mm_h"]:
        dry = (df[k["field"]] <= thr).to_numpy()
        comb1, h1, short = year_harmonic(df[dry].reset_index(drop=True), d[dry], cfg, pos, (f[dry], empty))
        m = comb0.merge(comb1, on=["band", "cal_year", "cal_month"], suffixes=("_all", "_dry"), how="left")
        rainy = df.assign(r=~dry).groupby(["band", "cal_month"])["r"].mean().rename("rainy_share").reset_index()
        monthly.append(m.merge(rainy, on=["band", "cal_month"]).assign(threshold_mm_h=thr))
        hh = h0.merge(h1, on="band", suffixes=("_all", "_dry"))
        hh["amplitude_change"] = hh["amplitude_dry"] - hh["amplitude_all"]
        hh["phase_change"] = occ.phase_gap(hh["phase_dry"], hh["phase_all"])
        harm.append(hh.assign(threshold_mm_h=thr, rainy_vignettes=int((~dry).sum()),
                              rainy_positives=int(df.loc[~dry, pos].sum()), year_months_dropped=short))
    return pd.concat(monthly, ignore_index=True), pd.concat(harm, ignore_index=True)


def rain_pass(harm, base, cfg):
    """The pass criterion of the rain control, per threshold and band. Amplitude:
    |amplitude without the rainy vignettes - amplitude with every vignette| within the half-width of the
    band's baseline amplitude interval at [robust] holds_level (t-multiplier at the band's fewest
    years per month, as robust.holds). Phase: the month of maximum moves by at most [robust]
    phase_tolerance_months. base: the run's band_harmonic table (band, amplitude_se, min_years). A band
    without a 2024 amplitude or phase, or without a baseline interval, fails."""
    r = cfg["robust"]
    b = base[["band", "amplitude", "amplitude_se", "min_years"]].rename(columns={
        "amplitude": "baseline_amplitude", "amplitude_se": "baseline_amplitude_se",
        "min_years": "baseline_min_years"})
    t = harm.merge(b, on="band", how="left", validate="many_to_one")
    tm = stats.t.ppf(0.5 + r["holds_level"] / 2, t["baseline_min_years"] - 1)
    t["baseline_amplitude_half"] = tm * t["baseline_amplitude_se"]
    t["pass_amplitude"] = (t["amplitude_change"].abs() <= t["baseline_amplitude_half"]).to_numpy(bool)
    t["pass_phase"] = (t["phase_change"] <= r["phase_tolerance_months"]).to_numpy(bool)
    t["passes"] = t["pass_amplitude"] & t["pass_phase"]
    return t


# --- the full span ---------------------------------------------------------------------------------

def rainy_dry_rates(df, thr, field, pos, dtab):
    """Positives per vignette in rainy (above thr) and dry vignettes, over all and per band; and the
    rain-class fit's O/E per class (place, month and wind held), over all and per region x sub-swath.
    In the joint fit E sums to O within each region, so O/E compares the classes on one scale."""
    rainy = (df[field] > thr).to_numpy()
    g = pd.DataFrame({"band": df["band"].to_numpy(), "rainy": rainy, "pos": df[pos].to_numpy()})
    rows = []
    for key, x in [("all", g)] + [(b, x) for b, x in g.groupby("band")]:
        r, dr = x[x["rainy"]], x[~x["rainy"]]
        rows.append({"threshold_mm_h": thr, "scope": "band", "unit": key,
                     "rainy_vignettes": len(r), "rainy_positives": int(r["pos"].sum()),
                     "dry_vignettes": len(dr), "dry_positives": int(dr["pos"].sum()),
                     "rainy_rate": r["pos"].mean() if len(r) else np.nan,
                     "dry_rate": dr["pos"].mean() if len(dr) else np.nan})
    oe = dtab.groupby(["region", "subswath", "rain_class"])[["n", "O", "E"]].sum().reset_index()
    for key, x in [("all", oe)] + [(f"{a} {b}", x) for (a, b), x in oe.groupby(["region", "subswath"])]:
        s = x.groupby("rain_class")[["n", "O", "E"]].sum()
        get = lambda cl, col: float(s.loc[cl, col]) if cl in s.index else 0.0  # noqa: E731
        rows.append({"threshold_mm_h": thr, "scope": "region_subswath", "unit": key,
                     "rainy_vignettes": int(get(1, "n")), "rainy_positives": int(get(1, "O")),
                     "dry_vignettes": int(get(0, "n")), "dry_positives": int(get(0, "O")),
                     "rainy_rate": get(1, "O") / get(1, "n") if get(1, "n") else np.nan,
                     "dry_rate": get(0, "O") / get(0, "n") if get(0, "n") else np.nan,
                     "rainy_OE": get(1, "O") / get(1, "E") if get(1, "E") else np.nan,
                     "dry_OE": get(0, "O") / get(0, "E") if get(0, "E") else np.nan})
    t = pd.DataFrame(rows)
    t["rate_ratio"] = t["rainy_rate"] / t["dry_rate"]
    t["OE_ratio"] = t["rainy_OE"] / t["dry_OE"]
    return t


def full_span_test(df, cfg, pos="human_positive", lap=None):
    """df: the panel's vignettes in the IMERG months, prepared (det.prepare), every one with a rain
    value in [rain] field. The primary cycle (d by wind bin, the run's curves) against the cycle with
    d by wind bin and rain class, per threshold, on these same vignettes. lap(name, t0) records the
    runtime of each fit. Returns the harmonic comparison with the pass criterion, the band cycles
    (calendar-month means) of both, the rain-class d tables, the rainy-dry rates and counts."""
    lap = lap or (lambda name, t0: None)
    k, field = cfg["rain"], cfg["rain"]["field"]
    if df[field].isna().any():
        raise ValueError(f"{int(df[field].isna().sum()):,} vignettes without a rain value; missing rain is not imputed")
    t0 = time.time()
    d0 = occ.attach_d(df, det.estimate_d(df, cfg, pos=pos), cfg)
    _, _, s0, h0, n0 = rb.band_cycle(df, d0, cfg, pos)
    lap("primary", t0)
    base = h0[["band", "amplitude", "amplitude_se", "min_years"]]
    cfg_r = var.apply(cfg, {"detectability.curves": RAIN_CURVES})
    harm, cycles, dtabs, rates = [], [s0.assign(cycle="primary", threshold_mm_h=np.nan)], [], []
    counts = {"vignettes": len(df), "positives": int(df[pos].sum()),
              "primary_group_year_months_dropped": n0["group_year_months_dropped"],
              "primary_group_months_below_min_years": n0["group_months_below_min_years"]}
    for thr in k["thresholds_mm_h"]:
        t0 = time.time()
        df["rain_class"] = (df[field] > thr).astype(int)
        dtab = det.estimate_d(df, cfg_r, pos=pos)
        if int(round(dtab["O"].sum())) != counts["positives"]:
            raise ValueError(f"the rain-class fit at {thr:g} mm/h holds {dtab['O'].sum():,.0f} positives, "
                             f"the vignettes {counts['positives']:,}")
        d1 = occ.attach_d(df, dtab, cfg_r)
        _, _, s1, h1, n1 = rb.band_cycle(df, d1, cfg_r, pos)
        lap(f"rain_{thr:g}mm", t0)
        hh = h0[["band", "n_months", "amplitude", "phase", "amplitude_se", "min_years"]].merge(
            h1[["band", "n_months", "amplitude", "phase", "amplitude_se", "min_years"]], on="band", how="outer",
            suffixes=("_primary", "_rain"), validate="one_to_one")
        hh["amplitude_change"] = hh["amplitude_rain"] - hh["amplitude_primary"]
        hh["phase_change"] = occ.phase_gap(hh["phase_rain"], hh["phase_primary"])
        rainy = int(df["rain_class"].sum())
        harm.append(rain_pass(hh, base, cfg).assign(threshold_mm_h=thr, rainy_vignettes=rainy,
                                                    rainy_positives=int(df.loc[df["rain_class"] == 1, pos].sum())))
        cycles.append(s1.assign(cycle="rain_controlled", threshold_mm_h=thr))
        dtabs.append(dtab.assign(threshold_mm_h=thr))
        rates.append(rainy_dry_rates(df, thr, field, pos, dtab))
        counts[f"rainy_{thr:g}mm"] = rainy
        counts[f"rain_group_year_months_dropped_{thr:g}mm"] = n1["group_year_months_dropped"]
        counts[f"joint_iterations_{thr:g}mm"] = dtab.attrs["iterations"]
        counts[f"d_bins_E0_merged_{thr:g}mm"] = int((dtab["E"] == 0).sum())
    df.drop(columns="rain_class", inplace=True)
    harm = pd.concat(harm, ignore_index=True)
    for thr, g in harm.groupby("threshold_mm_h"):
        counts[f"bands_pass_{thr:g}mm"] = int(g["passes"].sum())
        counts[f"bands_{thr:g}mm"] = len(g)
    return harm, pd.concat(cycles, ignore_index=True), pd.concat(dtabs, ignore_index=True), \
        pd.concat(rates, ignore_index=True), counts


def full_span_summary(harm, rates):
    """Per threshold, from full_span_test's harmonic comparison and rates: the largest absolute
    amplitude change and the largest phase change (months) over the bands, each with its band, and the
    rainy-to-dry O/E ratio over all vignettes (place, month and wind held). Written to the provenance so
    the registry reads them behind the gate. A band without a phase change is refused: the largest
    change would then be taken over fewer bands than the test ran on."""
    out = {}
    for thr, g in harm.groupby("threshold_mm_h"):
        if g["amplitude_change"].isna().any() or g["phase_change"].isna().any():
            raise ValueError(f"at {thr:g} mm/h a band has no amplitude or phase change: "
                             f"{sorted(g.loc[g[['amplitude_change', 'phase_change']].isna().any(axis=1), 'band'])}")
        a = g.loc[g["amplitude_change"].abs().idxmax()]
        p = g.loc[g["phase_change"].abs().idxmax()]
        allr = rates[(rates["threshold_mm_h"] == thr) & (rates["scope"] == "region_subswath")
                     & (rates["unit"] == "all")]
        if len(allr) != 1:
            raise ValueError(f"at {thr:g} mm/h the rates hold {len(allr)} all-vignette O/E rows, not 1")
        out.update({f"max_amplitude_change_{thr:g}mm": abs(float(a["amplitude_change"])),
                    f"max_amplitude_change_band_{thr:g}mm": a["band"],
                    f"max_phase_change_{thr:g}mm": abs(float(p["phase_change"])),
                    f"max_phase_change_band_{thr:g}mm": p["band"],
                    f"held_ratio_{thr:g}mm": float(allr["OE_ratio"].iloc[0])})
    return out


def read_rain_join(panel_prov_path):
    """The rain join, refused unless its content matches its provenance and it was joined to the clean
    archive behind the panel's wind (the panel's recorded wind sha is the current wind join's output,
    whose clean input is the rain join's)."""
    c.require(RAIN, RAIN_PROV, WIND_PROV, panel_prov_path)
    rp = pd.read_csv(RAIN_PROV).set_index("metric")["value"]
    wp = pd.read_csv(WIND_PROV).set_index("metric")["value"]
    pp = pd.read_csv(panel_prov_path).set_index("metric")["value"]
    if maps.sha256_of_gz_content(RAIN) != rp["output_rain_sha256"]:
        raise ValueError(f"{RAIN.name} does not match its provenance; rebuild it from the deposit (analysis/release/deposit_inputs.py)")
    if pp["input_wind_sha256"] != wp["output_wind_sha256"]:
        raise ValueError("the panel was built from another wind join than the current one; rebuild the panel")
    if rp["input_clean_sha256"] != wp["input_clean_sha256"]:
        raise ValueError("the rain and the wind were joined to different clean archives; rerun the older join")
    r = pd.read_csv(RAIN, usecols=RAIN_COLS, dtype={"esa_id": str, "rain_month_pulled": "boolean"})
    return r, rp


def selftest():
    # the fixtures' years count from July 2021
    cfg = var.apply(c.load_config(), {"years.first_july": 2021})
    fails = []

    def check(name, got, want, tol=1e-9):
        ok = np.allclose(got, want, atol=tol, rtol=0, equal_nan=True)
        print(f"  {name}: {'PASS' if ok else 'FAIL'}" + ("" if ok else f" (got {got}, want {want})"))
        if not ok:
            fails.append(name)

    # One band, 2024, every month, four strata, d = 1. Each stratum-month: 100 dry vignettes with 5
    # positives, and 10 rainy ones (2 mm/h) with none. All vignettes: 5/110 = 0.0454545. Without rain
    # above 1 mm/h: 5/100. Flat in both, so amplitude 0 both ways.
    rows = []
    for m in range(1, 13):
        for sw in ("WV1", "WV2"):
            for pdn in ("ascending", "descending"):
                rows += [dict(band="0to15", subswath=sw, pass_direction=pdn, cal_year=2024, cal_month=m,
                              rain_mean=0.0, human_positive=i < 5) for i in range(100)]
                rows += [dict(band="0to15", subswath=sw, pass_direction=pdn, cal_year=2024, cal_month=m,
                              rain_mean=2.0, human_positive=False) for _ in range(10)]
    df = pd.DataFrame(rows).assign(lat=5.0, lon=0.0)
    monthly, harm = rain_test(df, np.ones(len(df)), var.apply(cfg, {"rain.thresholds_mm_h": [1.0]}))
    check("rate with all vignettes", monthly["rate_all"].iloc[0], 5 / 110)
    check("rate without rain", monthly["rate_dry"].iloc[0], 0.05)
    check("rainy share", monthly["rainy_share"].iloc[0], 10 / 110)
    check("amplitude unchanged at 0", [harm["amplitude_all"].iloc[0], harm["amplitude_dry"].iloc[0]], [0.0, 0.0])
    check("rainy vignettes", harm["rainy_vignettes"].iloc[0], 10 * 4 * 12)

    # Pass criterion. Baseline amplitude_se 0.1 with 8 years: t(0.95, 7) = 1.8945786, half-width
    # 0.18945786. Band a: change 0.05, phase 1.5 -> both pass (1.5 is at the tolerance). Band b:
    # change -0.2, |0.2| > 0.189 -> amplitude fails. Band c: change 0, phase 1.6 > 1.5 -> phase fails.
    # Band d: change 0.1, phase NaN (no 2024 phase) -> phase fails. Band e: no baseline -> fails.
    h = pd.DataFrame({"band": list("abcde"), "amplitude_change": [0.05, -0.2, 0.0, 0.1, 0.0],
                      "phase_change": [1.5, 0.0, 1.6, np.nan, 0.0]})
    base = pd.DataFrame({"band": list("abcd"), "amplitude": 0.5, "amplitude_se": 0.1, "min_years": 8})
    p = rain_pass(h, base, cfg)
    check("pass half-width", p["baseline_amplitude_half"].iloc[0], 0.18945786, tol=1e-7)
    check("pass amplitude", p["pass_amplitude"].to_numpy(float), [1, 0, 1, 1, 0])
    check("pass phase", p["pass_phase"].to_numpy(float), [1, 1, 0, 0, 1])
    check("passes", p["passes"].to_numpy(float), [1, 0, 0, 0, 0])

    # The full span. Two bands (one cell each), three July-to-June years (July 2021 to June 2024), four
    # strata, one wind bin (5 m/s), so the primary d is 1. Per stratum and month:
    #   band 0to15, rain that hides nothing: 100 dry vignettes with 6 positives in January to June and
    #     4 in July to December, plus 50 rainy vignettes (2 mm/h) in July to December with 2 positives,
    #     the dry rate of those months. Both cycles read 0.06 in January to June and 6/150 = 0.04 in
    #     July to December: a square wave of step 0.02 about 0.05.
    #   band 15to30, rain that hides every ISW: 100 dry vignettes with 5 positives every month, plus 50
    #     rainy ones in July to December with none. The primary reads 0.05, then 5/150 = 0.0333: a
    #     square wave of step 0.016667 about 0.041667. With d by rain class the rainy d is 0 (O = 0,
    #     E > 0), so every month reads the dry rate: flat, amplitude 0.
    # The annual harmonic of a square wave of step D about mean M, high in months 1-6, has R = (2/12) D
    # |sum_{m=1..6} e^{i pi m/6}| = (D/6) / sin(pi/12) = 0.6439505 D and its maximum at month 3.5. So
    # both primary amplitudes are 0.6439505 x 0.4 = 0.2575802 (D/M = 0.4 in both bands), phase 3.5.
    # Identical years: amplitude_se 0 and half-width 0. The change is 0 in 0to15 (to rounding, so its
    # pass against a half-width of 0 is not tested here; rain_pass is, above) and -0.2575802 in 15to30,
    # which fails on amplitude. Rates at 0 mm/h: 0to15 rainy 2/50 = 0.04 and dry
    # (6 x 6 + 4 x 6) / 1200 = 0.05; 15to30 rainy 0 and dry 0.05. The rain-class fit's O/E, per region
    # (0to15 at 5N is the tropics, 15to30 at 20N the extratropics): in the tropics the two classes
    # share each month's rate, so O/E is 1 in both; in the extratropics the rainy d is 0 and lam is one
    # constant, scaled so that sum lam = O = 60 per stratum-year over its 1,500 vignettes: lam = 0.04,
    # E_dry = 0.04 x 1,200 = 48 against O_dry = 60, so O/E 1.25 dry and 0 rainy.
    rows = []
    for cy, cm in [(y, m) for y in (2021, 2022, 2023, 2024) for m in range(1, 13)]:
        if not (2021, 7) <= (cy, cm) <= (2024, 6):
            continue
        for sw in ("WV1", "WV2"):
            for pdn in ("ascending", "descending"):
                base_row = dict(subswath=sw, pass_direction=pdn, cal_year=cy, cal_month=cm,
                                oswEcmwfWindSpeed=5.0, lon=0.0)
                p_dry = 6 if cm <= 6 else 4
                rows += [dict(base_row, band="0to15", lat=5.0, rain_mean=0.0, human_positive=i < p_dry)
                         for i in range(100)]
                rows += [dict(base_row, band="15to30", lat=20.0, rain_mean=0.0, human_positive=i < 5)
                         for i in range(100)]
                if cm >= 7:
                    rows += [dict(base_row, band="0to15", lat=5.0, rain_mean=2.0, human_positive=i < 2)
                             for i in range(50)]
                    rows += [dict(base_row, band="15to30", lat=20.0, rain_mean=2.0, human_positive=False)
                             for _ in range(50)]
    full = pd.DataFrame(rows)
    full["jj_year"] = rb.jj_year(full["cal_year"], full["cal_month"], 2021)
    full = det.prepare(full, cfg)
    fh, fcyc, fd, frates, fcounts = full_span_test(full, var.apply(cfg, {"rain.thresholds_mm_h": [0.0]}))
    fh = fh.set_index("band")
    amp = (1 / 6) / np.sin(np.pi / 12) * 0.4  # 0.2575802
    check("full: primary amplitudes", fh["amplitude_primary"].to_numpy(), [amp, amp], tol=1e-9)
    check("full: primary phases", fh["phase_primary"].to_numpy(), [3.5, 3.5], tol=1e-9)
    check("full: rain-controlled amplitudes", fh["amplitude_rain"].to_numpy(), [amp, 0.0], tol=1e-9)
    check("full: half-widths 0 (identical years)", fh["baseline_amplitude_half"].to_numpy(), [0.0, 0.0], tol=1e-12)
    check("full: amplitude change", fh["amplitude_change"].to_numpy(), [0.0, -amp], tol=1e-9)
    check("full: 0to15 phase change", fh.loc["0to15", "phase_change"], 0.0, tol=1e-9)
    check("full: 15to30 fails on amplitude", fh.loc["15to30", ["pass_amplitude"]].to_numpy(float), [0])
    rr = frates[frates["scope"] == "band"].set_index("unit")
    check("full: rainy and dry rates, 0to15", rr.loc["0to15", ["rainy_rate", "dry_rate"]].to_numpy(float), [0.04, 0.05])
    check("full: rainy and dry rates, 15to30", rr.loc["15to30", ["rainy_rate", "dry_rate"]].to_numpy(float), [0.0, 0.05])
    oe = frates[frates["scope"] == "region_subswath"].set_index("unit")
    check("full: O/E by class, tropics WV1", oe.loc["tropics WV1", ["rainy_OE", "dry_OE"]].to_numpy(float), [1.0, 1.0],
          tol=1e-8)
    check("full: O/E by class, extratropics WV1",
          oe.loc["extratropics WV1", ["rainy_OE", "dry_OE"]].to_numpy(float), [0.0, 1.25], tol=1e-8)
    check("full: positives counted", fcounts["positives"], int(full["human_positive"].sum()))
    no_rain = full.assign(rain_mean=np.where(np.arange(len(full)) == 0, np.nan, full["rain_mean"]))
    try:
        full_span_test(no_rain, cfg)
        refused = False
    except ValueError:
        refused = True
    check("full: a vignette without rain is refused", float(refused), 1.0)

    # The summary the registry reads. At 0 mm/h, changes 0.01, -0.03, 0.02 in bands a, b, c: the
    # largest absolute amplitude change is 0.03, in b. Phase changes 0.1, 0.05, -0.2: largest 0.2, in c.
    # At 1 mm/h, 0.002, 0.001, -0.004 -> 0.004 in c; phases 0.3, 0, 0 -> 0.3 in a. O/E ratios over all
    # vignettes 0.85 and 0.75; the band rows of the rates are not read.
    sh = pd.DataFrame({"threshold_mm_h": [0.0] * 3 + [1.0] * 3, "band": list("abcabc"),
                       "amplitude_change": [0.01, -0.03, 0.02, 0.002, 0.001, -0.004],
                       "phase_change": [0.1, 0.05, -0.2, 0.3, 0.0, 0.0]})
    sr = pd.DataFrame({"threshold_mm_h": [0.0, 0.0, 1.0, 1.0], "scope": ["region_subswath", "band"] * 2,
                       "unit": ["all"] * 4, "OE_ratio": [0.85, 9.9, 0.75, 9.9]})
    s = full_span_summary(sh, sr)
    check("summary: largest amplitude change", [s["max_amplitude_change_0mm"], s["max_amplitude_change_1mm"]],
          [0.03, 0.004])
    check("summary: its band", float(s["max_amplitude_change_band_0mm"] == "b"
                                     and s["max_amplitude_change_band_1mm"] == "c"), 1.0)
    check("summary: largest phase change", [s["max_phase_change_0mm"], s["max_phase_change_1mm"]], [0.2, 0.3])
    check("summary: its band", float(s["max_phase_change_band_0mm"] == "c"
                                     and s["max_phase_change_band_1mm"] == "a"), 1.0)
    check("summary: held ratio", [s["held_ratio_0mm"], s["held_ratio_1mm"]], [0.85, 0.75])
    try:
        full_span_summary(sh.assign(phase_change=[np.nan] + [0.0] * 5), sr)
        refused = False
    except ValueError:
        refused = True
    check("summary: a band without a phase change is refused", float(refused), 1.0)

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
    panel_prov = a.run_dir / "panel" / "analysis_panel.provenance.csv"
    d_path = a.run_dir / "detectability" / "detectability.csv"
    base_path = a.run_dir / "robust" / "band_harmonic.csv"
    c.require(panel_path, panel_prov, d_path, base_path)
    t0, tick = c.utc_now(), time.time()
    out = a.run_dir / "rain"
    out.mkdir(parents=True, exist_ok=True)
    pos = "human_positive"
    timing = {}

    def lap(name, t):
        timing[name] = round(time.time() - t, 1)
        print(f"  [{name}] {timing[name]}s", flush=True)

    t = time.time()
    try:
        rain, rprov = read_rain_join(panel_prov)
    except ValueError as e:
        sys.exit(f"refusing: {e}")
    lap("read rain join", t)
    t = time.time()
    panel = pd.read_csv(panel_path, dtype={"esa_id": str, "date": str, "ym": str})
    cfg = var.resolve_years(cfg, panel)
    df, sel = var.select_panel(panel, cfg)
    del panel
    df = det.prepare(df, cfg)
    lap("read panel", t)
    if df["esa_id"].duplicated().any():
        sys.exit("refusing: the panel holds an esa_id twice")
    df = df.merge(rain, on="esa_id", how="left", validate="one_to_one")
    del rain
    counts = {**sel, "n_panel": len(df)}

    # 2024, as first built: the run's d, and the strata of every year (one year alone can separate)
    t = time.time()
    d = occ.attach_d(df, pd.read_csv(d_path), cfg)
    fac, empty = rb.stratum_effects(df, d, cfg)
    yr = (df["cal_year"] == cfg["rain"]["year"]).to_numpy()
    y = df[yr].reset_index(drop=True)
    has = y[cfg["rain"]["field"]].notna().to_numpy()
    counts.update({"vignettes_year": len(y), "positives_year": int(y[pos].sum()), "without_rain": int((~has).sum()),
                   "platforms": ",".join(sorted(y["platform"].unique()))})
    if not has.all():
        sys.exit(f"refusing: {int((~has).sum()):,} vignettes of {cfg['rain']['year']} without a rain value")
    monthly, harm = rain_test(y, d[yr], cfg, factors=(fac[yr], empty))
    del y, d, fac
    harm = rain_pass(harm, pd.read_csv(base_path), cfg)
    for thr, g in harm.groupby("threshold_mm_h"):
        counts[f"bands_pass_{thr:g}mm"] = int(g["passes"].sum())
        counts[f"bands_{thr:g}mm"] = len(g)
    monthly.to_csv(out / "rain_by_band_month.csv", index=False)
    harm.to_csv(out / "rain_harmonic.csv", index=False)
    lap("2024 test", t)

    # The full span: every panel month IMERG covers. A panel month in the IMERG range that the rain
    # pull has not finished, or a vignette in it without a rain value, refuses.
    first, last = (s.replace("-", "") for s in rprov["input_rain_months"].split(":"))
    in_span = df["ym"].between(first, last).to_numpy()
    pulled = df["rain_month_pulled"].eq(True).to_numpy()
    if (in_span & ~pulled).any():
        sys.exit(f"refusing: panel months in {first}:{last} the rain pull has not finished: "
                 f"{sorted(df.loc[in_span & ~pulled, 'ym'].unique())}")
    df = df[in_span].reset_index(drop=True)
    missing = df[cfg["rain"]["field"]].isna()
    counts.update({"full_months": f"{first}:{last}", "full_panel_months": int(df["ym"].nunique()),
                   "full_without_rain": int(missing.sum())})
    if missing.any():
        sys.exit(f"refusing: {int(missing.sum()):,} panel vignettes in {first}:{last} without a rain value, in "
                 f"{sorted(df.loc[missing, 'ym'].unique())}; nothing filled or dropped")
    fharm, fcyc, fd, frates, fcounts = full_span_test(df, cfg, pos, lap)
    counts.update({f"full_{k}": v for k, v in fcounts.items()})
    try:
        counts.update({f"full_{k}": v for k, v in full_span_summary(fharm, frates).items()})
    except ValueError as e:
        sys.exit(f"refusing: {e}")
    fharm.to_csv(out / "rain_full_harmonic.csv", index=False)
    fcyc.to_csv(out / "rain_full_band_cycle.csv", index=False)
    fd.to_csv(out / "rain_full_d.csv", index=False)
    frates.to_csv(out / "rain_full_rates.csv", index=False)

    inputs = {"panel": panel_path, "panel_provenance": panel_prov, "detectability": d_path,
              "band_harmonic": base_path, "rain": RAIN, "rain_provenance": RAIN_PROV, "wind_provenance": WIND_PROV}
    c.write_provenance(out / "rain.provenance.csv", inputs,
                       {**counts, "rain_output_sha256": rprov["output_rain_sha256"],
                        **{f"runtime_{k}": v for k, v in timing.items()}}, t0)
    pd.set_option("display.width", 200)
    print(harm[["threshold_mm_h", "band", "amplitude_all", "amplitude_dry", "amplitude_change", "phase_change",
                "baseline_amplitude_half", "pass_amplitude", "pass_phase", "passes",
                "rainy_vignettes"]].to_string(index=False))
    print(fharm[["threshold_mm_h", "band", "amplitude_primary", "amplitude_rain", "amplitude_change",
                 "baseline_amplitude_half", "phase_primary", "phase_rain", "phase_change", "pass_amplitude",
                 "pass_phase", "passes", "rainy_vignettes"]].to_string(index=False))
    print(frates[frates["unit"] == "all"].to_string(index=False))
    for k, v in counts.items():
        print(f"  {k}: {v}")
    print(f"=== done, {time.time() - tick:.0f}s ===")


if __name__ == "__main__":
    main()
