#!/usr/bin/env python3
"""Synthetic suite: the seasonal stages' estimator and tests on positives drawn from known rates.

Keeps the real panel (every vignette's place, time, sub-swath, pass, platform and wind) and
replaces human_positive with positives drawn from known rates. Each replicate runs the stages' own
functions: d(U10) (detectability.py, either estimator), the estimator (occurrence.py), the band cycle
and both forms of the robust test (robust.py), and the pass-direction check (sensitivity.py).

Cases (one process each, so they can run side by side; --summarize merges them):
  null      no cycle, no wind effect           robust test rejects at no more than its nominal rate
  wind      d(U10) only, occurrence flat       d recovered (one pass and joint); flat by the test
  cycle     annual cycle, antiphase N/S        amplitude and phase covered; antiphase; power
  trend     linear trend only                  not reported as a cycle
  alias     antiphase between pass directions  flagged by the pass-direction check
  platform  a step between platforms           no cycle in the S1A-only or the balanced variant
  mda_<a>   cycle of amplitude a               power per band, for the minimum detectable amplitude

Clustered cases, drawn with the calibrated effects in --clustering (clustering.json):
  null_c, cycle_c, mdac_<a>                     as above, positives clustered like the archive's
  reallike_c   each band's monthly profile       power at the archive's own cycle (--profile)

    python analysis/seasonal/synthetic/run_suite.py --selftest
    python analysis/seasonal/synthetic/run_suite.py --panel-run runs/<stamp>_reproduce --out runs/<stamp>_synthetic --case null
    python analysis/seasonal/synthetic/run_suite.py --panel-run runs/<stamp>_reproduce --out runs/<stamp>_synthetic \
        --case null_c --clustering analysis/seasonal/synthetic/clustering.json
    python analysis/seasonal/synthetic/run_suite.py --out runs/<stamp>_synthetic --summarize
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as c  # noqa: E402
import detectability as det  # noqa: E402
import occurrence as occ  # noqa: E402
import robust as rb  # noqa: E402
import sensitivity as sens  # noqa: E402
import variants as var  # noqa: E402

# The test fixture for detectability: shaped like the archive's (peak 3 to 5 m/s, zero
# near 12 m/s). Piecewise linear through these knots, zero beyond the last.
D_KNOTS = ([0.0, 4.0, 12.0], [0.5, 1.0, 0.0])
CYCLE = {"amplitude": 0.5, "phase_north": 8.0, "phase_south": 2.0}
ALIAS = {"amplitude": 0.5, "phase_ascending": 8.0, "phase_descending": 2.0}
TREND = 0.25          # the rate rises linearly from 0.75 to 1.25 times its mean across the span
PLATFORM_STEP = 1.5   # every platform but S1A at 1.5 times the S1A rate
MDA_AMPLITUDES = [0.05, 0.1, 0.2, 0.3]
# Power at which an amplitude counts as detectable: 0.8, the convention.
MDA_POWER = 0.8

CASES = {
    "null": dict(wind=False, reps=200),
    "wind": dict(wind=True, reps=200, estimators=["one_pass", "joint"], d_coverage=True),
    "cycle": dict(wind=True, reps=200, cycle=CYCLE, coverage=True, pass_check=True, estimators=["one_pass", "joint"]),
    "trend": dict(wind=True, reps=200, trend=TREND),
    "alias": dict(wind=True, reps=200, alias=ALIAS, pass_check=True),
    "platform": dict(wind=True, reps=200, platform=PLATFORM_STEP,
                     variants={"baseline": {}, "platforms_s1a": {"panel.platforms": ["s1a"]},
                               "panel_balanced": {"panel.balanced": True}}),
}
for _a in MDA_AMPLITUDES:
    CASES[f"mda_{_a}"] = dict(wind=True, reps=100, cycle=dict(CYCLE, amplitude=_a))
# Clustered. Power on the archive is far below the independent suite's, so the sweep reaches the
# largest amplitude the 1 + a cos form allows. Only the joint estimator: it is the baseline, and the
# one pass doubles the cost.
MDAC_AMPLITUDES = [0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
CASES["null_c"] = dict(wind=False, reps=200, clustered=True)
CASES["cycle_c"] = dict(wind=True, reps=200, cycle=CYCLE, coverage=True, clustered=True)
CASES["reallike_c"] = dict(wind=True, reps=100, profile=True, clustered=True)
for _a in MDAC_AMPLITUDES:
    CASES[f"mdac_{_a}"] = dict(wind=True, reps=100, cycle=dict(CYCLE, amplitude=_a), clustered=True)
PROGRESS_S = 60


def d_true(u):
    return np.interp(u, *D_KNOTS, right=0.0)


def cycle_factor(cal_month, lat, amplitude, phase_north, phase_south):
    phase = np.where(lat >= 0, phase_north, phase_south)
    return 1 + amplitude * np.cos(2 * np.pi * (cal_month - phase) / 12)


def alias_factor(cal_month, pass_direction, amplitude, phase_ascending, phase_descending):
    phase = np.where(pass_direction == "ascending", phase_ascending, phase_descending)
    return 1 + amplitude * np.cos(2 * np.pi * (cal_month - phase) / 12)


def trend_factor(cal_year, cal_month, tau):
    t = np.asarray(cal_year) * 12 + np.asarray(cal_month)
    s = (t - (t.min() + t.max()) / 2) / ((t.max() - t.min()) / 2)
    return 1 + tau * s


def profile_factor(band, cal_month, profile):
    """Each band's monthly profile over its own twelve-month mean: profile is a band_cycle.csv (band,
    cal_month, mean). A band or month missing from it refuses."""
    t = profile.pivot(index="band", columns="cal_month", values="mean")
    if t.isna().any().any() or t.shape[1] != 12:
        raise ValueError("the profile lacks a month in some band")
    f = t.div(t.mean(axis=1), axis=0).stack()
    out = f.reindex(pd.MultiIndex.from_arrays([np.asarray(band), np.asarray(cal_month)])).to_numpy()
    if np.isnan(out).any():
        raise ValueError("a vignette's band is not in the profile")
    return out


def lognormal_factor(z, sigma):
    """exp(sigma z - sigma^2 / 2): mean one for standard normal z."""
    return np.exp(sigma * z - sigma ** 2 / 2)


def cluster_units(df, cfg):
    """Integer codes per vignette: the pass of its datatake through its band cell (platform and
    datatake from esa_id, as build_panel.datatake_check), its cell-year-month, and its band's index
    in the config's band order."""
    p = df["esa_id"].str.split("-", expand=True)
    cell = pd.Series(rb.cell_id(df["lat"], df["lon"], cfg["robust"]["band_cell_deg"]), index=df.index).astype(str)
    e = cfg["bands"]["edges"]
    labels = [f"{a}to{b}" for a, b in zip(e[:-1], e[1:])]
    band = pd.Categorical(df["band"], categories=labels).codes
    if (band < 0).any():
        raise ValueError("a vignette outside the bands")
    return {"crossing": pd.factorize(p[0] + "_" + p[7] + "_" + cell)[0],
            "cellym": pd.factorize(cell + "_" + df["ym"].astype(str))[0], "band": band, "labels": labels}


def clustered_draw(p, units, clustering, rng):
    """Positives drawn with p times the two effects, clipped at 1. Returns the draw and the count and
    expected positives lost to the clip."""
    s_dt = clustering["sigma_datatake"]
    s_cm = np.array([clustering["sigma_cell_month"][b] for b in units["labels"]])[units["band"]]
    m = (lognormal_factor(rng.standard_normal(units["crossing"].max() + 1), s_dt)[units["crossing"]]
         * lognormal_factor(rng.standard_normal(units["cellym"].max() + 1)[units["cellym"]], s_cm))
    q = p * m
    over = q > 1
    return rng.random(len(p)) < np.minimum(q, 1.0), int(over.sum()), float((q[over] - 1).sum())


def crossing_excess(k, crossing, cellym):
    """Pairs of positives within a datatake's pass through a cell, over the pairs its cell-year-month
    rate predicts: sum k(k-1) / sum n(n-1) p^2. 1 when positives fall independently at that rate."""
    k = np.asarray(k, float)
    phat = (np.bincount(cellym, k) / np.bincount(cellym))[cellym]
    kc, nc = np.bincount(crossing, k), np.bincount(crossing).astype(float)
    pc = np.bincount(crossing, phat) / nc
    return float((kc * (kc - 1)).sum() / (nc * (nc - 1) * pc ** 2).sum())


def base_rate(df, dt):
    """Each 5-degree cell's real positive rate over its mean true d: the rate at full detectability."""
    g = df.assign(dt=dt).groupby("cell")
    return (g["human_positive"].transform("mean") / g["dt"].transform("mean").where(lambda x: x > 0)).fillna(0.0)


def probabilities(df, spec, profile=None):
    dt = d_true(df["oswEcmwfWindSpeed"].to_numpy()) if spec["wind"] else np.ones(len(df))
    p = base_rate(df, dt).to_numpy() * dt
    if spec.get("profile"):
        if profile is None:
            raise ValueError("this case needs --profile")
        p = p * profile_factor(df["band"].to_numpy(), df["cal_month"].to_numpy(), profile)
    if "cycle" in spec:
        p = p * cycle_factor(df["cal_month"].to_numpy(), df["lat"].to_numpy(), **spec["cycle"])
    if "alias" in spec:
        p = p * alias_factor(df["cal_month"].to_numpy(), df["pass_direction"].to_numpy(), **spec["alias"])
    if "trend" in spec:
        p = p * trend_factor(df["cal_year"].to_numpy(), df["cal_month"].to_numpy(), spec["trend"])
    if "platform" in spec:
        p = p * np.where(df["platform"].to_numpy() == "s1a", 1.0, spec["platform"])
    if p.max() > 1:
        raise ValueError(f"a synthetic probability exceeds 1 ({p.max():.3f})")
    return p


def replicate(df, cfg, pos, rng):
    """One run of the real stages on one synthetic draw."""
    dtab = det.estimate_d(df, cfg, pos=pos)
    d = occ.attach_d(df, dtab, cfg)
    rates, comb, s, h, _ = rb.band_cycle(df, d, cfg, pos)
    tests = rb.robust_tests(rates, cfg, rng)
    return dtab, d, rates, h, tests


def d_coverage(dtab, df, cfg, level):
    """Per bin: the true d on the same scale as the estimate, and whether d's exact Poisson interval
    holds it. O/E is relative, so the truth is scaled the way O/E is: sum(E * d) = sum(O) per curve."""
    keys = det.CURVE_KEYS[cfg["detectability"]["curves"]] + ["wind_bin"]
    tb = (df.assign(dt=d_true(df["oswEcmwfWindSpeed"].to_numpy())).groupby(keys)["dt"].mean()
          .rename("dt_bin").reset_index())
    t = dtab[dtab["E"] > 0].merge(tb, on=keys)
    curve = keys[:-1]
    t["d_ref"] = t["dt_bin"] * (t.groupby(curve)["O"].transform("sum")
                                / (t["E"] * t["dt_bin"]).groupby([t[k] for k in curve]).transform("sum"))
    a = 1 - level
    lo = np.where(t["O"] > 0, stats.chi2.ppf(a / 2, 2 * t["O"]) / 2, 0.0) / t["E"]
    hi = stats.chi2.ppf(1 - a / 2, 2 * t["O"] + 2) / 2 / t["E"]
    t["covered"] = (t["d_ref"] >= lo) & (t["d_ref"] <= hi)
    return t


def coverage_verdict(hits, level):
    """Pass when the coverage is not below nominal: the Clopper-Pearson interval reaches the level."""
    n, k = len(hits), int(np.sum(hits))
    lo, hi = cp(k, n)
    return {"n": n, "covered": k, "rate": k / n, "ci95": [lo, hi], "pass": bool(hi >= level)}


def cp(k, n):
    lo = stats.beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def rejection(tests, cfg):
    """Per band and form, the share of replicates the test rejects at each percentile."""
    rows = []
    for (label, band), g in tests.groupby(["label", "band"]):
        for pct in (90, 95):
            alpha = 1 - pct / 100
            for form, hit in [("shuffle", g["shuffle_amplitude"] > g[f"shuffle_q{pct}"]),
                              ("harmonic_rotation", g["glm_p"] <= alpha),
                              ("harmonic_rotation_holm", g["glm_p_holm"] <= alpha)]:
                k, n = int(hit.sum()), len(hit)
                lo, hi = cp(k, n)
                rows.append(dict(label=label, band=band, percentile=pct, form=form, n=n, rejected=k,
                                 rate=k / n, ci95_lo=lo, ci95_hi=hi, nominal=alpha))
    return pd.DataFrame(rows)


def nominal_verdict(rej):
    """A form passes at a percentile when no band's 95% interval on its rejection rate lies wholly
    above the nominal rate. Holm is family-wise, so its per-band rates sit at or below nominal."""
    out = {}
    for (label, form, pct), g in rej.groupby(["label", "form", "percentile"]):
        bad = sorted(g.loc[g["ci95_lo"] > g["nominal"], "band"])
        out[f"{label}|{form}|{pct}"] = {"pass": not bad, "bands_above_nominal": bad,
                                        "pooled_rate": float(g["rejected"].sum() / g["n"].sum())}
    return out


def composite(verd):
    """The composite verdicts per replicate: how often each form calls the whole result robust."""
    rows = []
    for (label, rep), v in verd.items():
        for pct in (90, 95):
            rows.append(dict(label=label, rep=rep, percentile=pct, shuffle_robust=v[pct]["shuffle_robust"],
                             glm_robust=v[pct]["glm_robust"]))
    t = pd.DataFrame(rows)
    out = {}
    for (label, pct), g in t.groupby(["label", "percentile"]):
        for form in ("shuffle_robust", "glm_robust"):
            k, n = int(g[form].sum()), len(g)
            out[f"{label}|{form}|{pct}"] = {"rate": k / n, "ci95": cp(k, n), "n": n}
    return out


def run_case(name, raw, cfg, out, seed, reps_override, log, clustering=None, profile=None):
    spec = CASES[name]
    reps = reps_override or spec["reps"]
    rng = np.random.default_rng(seed)
    df = det.prepare(raw, cfg)
    p = probabilities(df, spec, profile)
    units = None
    if spec.get("clustered"):
        if clustering is None:
            raise ValueError("a clustered case needs --clustering")
        units = cluster_units(df, cfg)
    clips = []
    level = cfg["occurrence"]["interval_level"]
    labels = ([(e, var.apply(cfg, {"detectability.estimator": e})) for e in spec.get("estimators", [])]
              or [(k, var.apply(cfg, s)) for k, s in spec.get("variants", {}).items()]
              or [("baseline", cfg)])
    masks = {lab: var.select_panel(df.assign(_row=np.arange(len(df))), cv)[0]["_row"].to_numpy() for lab, cv in labels}
    tests, harms, dcov, checks, verd = [], [], [], [], {}
    t0 = time.time()
    for r in range(reps):
        if units is None:
            df["syn"] = rng.random(len(df)) < p
        else:
            df["syn"], n_over, lost = clustered_draw(p, units, clustering, rng)
            clips.append({"rep": r, "clipped": n_over, "lost": lost, "expected": float(p.sum()),
                          "positives": int(df["syn"].sum()),
                          "crossing_excess": crossing_excess(df["syn"], units["crossing"], units["cellym"])})
        for lab, cv in labels:
            sub = df.iloc[masks[lab]].reset_index(drop=True) if len(masks[lab]) < len(df) else df
            dtab, d, rates, h, t = replicate(sub, cv, "syn", rng)
            tests.append(t.assign(label=lab, rep=r))
            verd[(lab, r)] = rb.verdicts(t, cv)
            harms.append(h.assign(label=lab, rep=r, positives=int(sub["syn"].sum())))
            if spec.get("d_coverage"):
                dcov.append(d_coverage(dtab, sub, cv, level).assign(label=lab, rep=r))
            if spec.get("pass_check"):
                checks.append(sens.pass_direction_check(sub, d, cv, "syn").assign(label=lab, rep=r))
        if time.time() - t0 > PROGRESS_S and (r + 1) % 10 == 0:
            log(f"  {name}: {r + 1}/{reps}, {time.time() - t0:.0f}s")
    secs = time.time() - t0

    tests, harms = pd.concat(tests, ignore_index=True), pd.concat(harms, ignore_index=True)
    tests.to_csv(out / f"{name}_tests.csv", index=False)
    harms.to_csv(out / f"{name}_harmonic.csv", index=False)
    rej = rejection(tests, cfg)
    rej.to_csv(out / f"{name}_rejection.csv", index=False)
    res = {"case": name, "spec": {k: v for k, v in spec.items() if k != "variants"}, "replicates": reps,
           "seed": seed, "runtime_s": round(secs, 1), "positives_mean": float(harms.groupby("rep")["positives"].first().mean()),
           "rejection": nominal_verdict(rej), "composite": composite(verd),
           "amplitude_median_by_band": {f"{lab}|{band}": round(float(v), 4) for (lab, band), v in
                                        harms.groupby(["label", "band"])["amplitude"].median().items()},
           "wald_null_median_by_band": {f"{lab}|{band}": round(float(v), 3) for (lab, band), v in
                                        tests.groupby(["label", "band"])["glm_wald_null_median"].median().items()},
           "wald_median_by_band": {f"{lab}|{band}": round(float(v), 3) for (lab, band), v in
                                   tests.groupby(["label", "band"])["glm_wald"].median().items()}}
    if clips:
        cl = pd.DataFrame(clips)
        cl.to_csv(out / f"{name}_clustering.csv", index=False)
        res["clustering"] = {**clustering, "clipped_mean": float(cl["clipped"].mean()),
                             "lost_share_of_expected": float(cl["lost"].sum() / cl["expected"].sum()),
                             "crossing_excess_median": float(cl["crossing_excess"].median())}
    if spec.get("d_coverage"):
        dc = pd.concat(dcov, ignore_index=True)
        dc.to_csv(out / f"{name}_d_replicates.csv", index=False)
        keys = ["label", "region", "subswath", "wind_bin"]
        dsum = dc.groupby(keys).agg(O_mean=("O", "mean"), d_mean=("d", "mean"), d_ref=("d_ref", "mean"),
                                    coverage=("covered", "mean")).reset_index()
        dsum["bias_ratio"] = dsum["d_mean"] / dsum["d_ref"]
        dsum.to_csv(out / f"{name}_d_by_bin.csv", index=False)
        res["d_coverage"] = {lab: {"all_bins": coverage_verdict(g["covered"], level),
                                   "bins_0_to_12": coverage_verdict(g.loc[g["wind_bin"] <= 12, "covered"], level),
                                   "bias_ratio_range_0_to_11": [float(dsum.loc[(dsum["label"] == lab) & (dsum["wind_bin"] <= 11), "bias_ratio"].min()),
                                                                float(dsum.loc[(dsum["label"] == lab) & (dsum["wind_bin"] <= 11), "bias_ratio"].max())]}
                             for lab, g in dc.groupby("label")}
    if spec.get("coverage"):
        res["coverage"], res["phase_gap_north_south_median"] = {}, {}
        for lab, hl in harms.groupby("label"):
            north = hl["band"].str.match(r"^\d")
            cy = spec["cycle"]
            truth = np.where(north, cy["phase_north"], cy["phase_south"])
            amp_cov = (hl["amplitude"] - cy["amplitude"]).abs() <= hl["amplitude_half"]
            ph_cov = occ.phase_gap(hl["phase"], truth) <= hl["phase_half"]
            res["coverage"][lab] = {"amplitude": coverage_verdict(amp_cov, level), "phase": coverage_verdict(ph_cov, level),
                                    "by_band": hl.assign(amp_covered=amp_cov, phase_covered=ph_cov).groupby("band")
                                    [["amp_covered", "phase_covered", "amplitude", "amplitude_half"]].mean().round(4).to_dict()}
            gap = hl.assign(north=north).groupby(["rep", "north"])["phase"].median().unstack()
            res["phase_gap_north_south_median"][lab] = float(np.median(occ.phase_gap(gap[True], gap[False])))
    if spec.get("pass_check"):
        ch = pd.concat(checks, ignore_index=True)
        ch.to_csv(out / f"{name}_pass_check.csv", index=False)
        res["pass_check_flag_rate_by_band"] = {f"{lab}|{b}": round(float(v), 4) for (lab, b), v in
                                               ch.groupby(["label", "band"])["flagged"].mean().items()}
    (out / f"results_{name}.json").write_text(json.dumps(res, indent=2, default=float) + "\n")
    log(f"{name}: done, {secs:.0f}s")
    return res


def summarize(out):
    """Merge the case files, score each case against its expected outcome, and the minimum detectable
    amplitude per band."""
    res = {p.stem.removeprefix("results_"): json.loads(p.read_text()) for p in sorted(out.glob("results_*.json"))}
    verdict = {}
    for case in ("null", "trend", "null_c"):
        if case in res:
            verdict[case] = {k: v["pass"] for k, v in res[case]["rejection"].items()}
    if "wind" in res:
        verdict["wind_d"] = {lab: v["all_bins"]["pass"] for lab, v in res["wind"]["d_coverage"].items()}
        verdict["wind_flat"] = {k: v["pass"] for k, v in res["wind"]["rejection"].items()}
    if "platform" in res:
        verdict["platform"] = {k: v["pass"] for k, v in res["platform"]["rejection"].items()
                               if not k.startswith("baseline")}
    if "alias" in res:
        fr = res["alias"]["pass_check_flag_rate_by_band"]
        verdict["alias"] = {"flag_rate_by_band": fr, "pass": all(v >= 0.95 for v in fr.values())}
    for case in ("cycle", "cycle_c"):
        if case in res:
            verdict[case] = {lab: {"amplitude": v["amplitude"]["pass"], "phase": v["phase"]["pass"],
                                   "antiphase_gap": res[case]["phase_gap_north_south_median"][lab]}
                             for lab, v in res[case]["coverage"].items()}
    if "reallike_c" in res:
        verdict["reallike_c"] = {"rejection": res["reallike_c"]["rejection"],
                                 "composite": res["reallike_c"]["composite"]}
    # power per band and form at each amplitude, from the rejection tables (0.5 is the cycle case)
    mda = {}
    families = {"": [(f"mda_{a}", a) for a in MDA_AMPLITUDES] + [("cycle", CYCLE["amplitude"])],
                "clustered|": [(f"mdac_{a}", a) for a in MDAC_AMPLITUDES] + [("cycle_c", CYCLE["amplitude"])]}
    for fam, names in families.items():
        mda.update(mda_table(out, names, fam))
    summary = {"cases": sorted(res), "verdict": verdict, "mda_power": MDA_POWER, "mda": mda,
               "runtime_s": {k: v["runtime_s"] for k, v in res.items()}}
    (out / "results.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(json.dumps(summary, indent=1, default=float))


def mda_table(out, names, prefix):
    """Power per band and form at each amplitude, from the rejection tables, and the amplitude where
    power first reaches MDA_POWER, interpolated linearly between the amplitudes run."""
    rows = []
    for name, amp in names:
        f = out / f"{name}_rejection.csv"
        if f.exists():
            t = pd.read_csv(f)
            # the cycle case runs both estimators; power is the baseline's (joint)
            rows.append(t[t["label"].isin(["baseline", "joint"])].assign(amplitude=amp))
    mda = {}
    if rows:
        pw = pd.concat(rows)
        pw.to_csv(out / f"power{'_clustered' if prefix else ''}.csv", index=False)
        for (form, pct, band), g in pw.groupby(["form", "percentile", "band"]):
            g = g.sort_values("amplitude")
            a, r = g["amplitude"].to_numpy(), g["rate"].to_numpy()
            above = np.flatnonzero(r >= MDA_POWER)
            if not len(above):
                v = f"> {a.max()}"
            elif above[0] == 0:
                v = f"<= {a[0]}"
            else:
                i = above[0]
                v = round(float(a[i - 1] + (MDA_POWER - r[i - 1]) * (a[i] - a[i - 1]) / (r[i] - r[i - 1])), 3)
            mda[f"{prefix}{form}|{pct}|{band}"] = v
    return mda


def selftest():
    fails = []

    def check(name, got, want, tol=1e-9):
        ok = np.allclose(got, want, atol=tol, rtol=0)
        print(f"  {name}: {'PASS' if ok else 'FAIL'}" + ("" if ok else f" (got {got}, want {want})"))
        if not ok:
            fails.append(name)

    # Knots (0, 0.5), (4, 1), (12, 0): at 2 m/s halfway up, 0.75; at 8 halfway down, 0.5; 20 is 0
    check("d_true", list(d_true(np.array([0.0, 2.0, 4.0, 8.0, 20.0]))), [0.5, 0.75, 1.0, 0.5, 0.0])
    # amplitude 0.5: north peaks in August (1.5), south in February; August in the south is 0.5
    check("cycle factor", list(cycle_factor(np.array([8, 2, 8]), np.array([10.0, -10.0, -10.0]), 0.5, 8.0, 2.0)),
          [1.5, 1.5, 0.5])
    # alias: ascending peaks in August (1.5); descending in February, so 0.5 in August
    check("alias factor", list(alias_factor(np.array([8, 8]), np.array(["ascending", "descending"]), 0.5, 8.0, 2.0)),
          [1.5, 0.5])
    # trend over May 2021 to October 2026: first month 0.75, last 1.25, midpoint 1
    ty, tm = np.array([2021, 2026, 2024]), np.array([5, 10, 1])
    # months 24257, 24322; mid 24289.5; 2024-01 is 24289: s = -0.5/32.5 = -0.0153846, factor 0.9961538
    check("trend factor", list(trend_factor(ty, tm, 0.25)), [0.75, 1.25, 0.9961538], tol=1e-6)
    # Clopper-Pearson for 95 of 100: interval (0.8872, 0.9836), reaches 0.95, passes; 85 of 100 does not
    v = coverage_verdict(np.r_[np.ones(95), np.zeros(5)], 0.95)
    check("coverage 95/100", [v["ci95"][0], v["ci95"][1], v["pass"]], [0.887164, 0.983569, 1], tol=1e-5)
    check("coverage 85/100 fails", coverage_verdict(np.r_[np.ones(85), np.zeros(15)], 0.95)["pass"], 0)
    # Nominal verdict: 30 rejections in 200 at nominal 0.10: CP lower 0.1036 > 0.10, fails; 25 in 200:
    # lower 0.0827, passes
    cfg = c.load_config()
    rej = pd.DataFrame([dict(label="b", band=b, form="shuffle", percentile=90, n=200, rejected=k, nominal=0.10,
                             ci95_lo=cp(k, 200)[0]) for b, k in [("x", 30), ("y", 25)]])
    nv = nominal_verdict(rej)["b|shuffle|90"]
    check("nominal verdict", [nv["pass"], nv["bands_above_nominal"] == ["x"]], [0, 1])
    # Poisson interval: O = 4, E = 2, d = 2. One bin: d_ref = dt * O / (E * dt) = 4 / 2 = 2, inside
    dtab = pd.DataFrame({"region": "tropics", "subswath": "WV1", "wind_bin": [4], "O": [4], "E": [2.0], "d": [2.0]})
    df = pd.DataFrame({"region": "tropics", "subswath": "WV1", "wind_bin": [4], "oswEcmwfWindSpeed": [4.0]})
    t = d_coverage(dtab, df, cfg, 0.95)
    check("d coverage", [t["d_ref"].iloc[0], bool(t["covered"].iloc[0])], [2.0, 1])

    # Lognormal effect, sigma 1: z = 0 gives exp(-0.5) = 0.606531; z = 1 gives exp(0.5) = 1.648721
    check("lognormal factor", list(lognormal_factor(np.array([0.0, 1.0]), 1.0)), [0.606531, 1.648721], tol=1e-6)
    # Excess pairs. One cell-year-month, two passes of two vignettes: pass A has 2 positives, pass B none.
    # Cell rate 2/4 = 0.5. Pairs found: 2 x 1 = 2. Predicted: 2 x 1 x 0.25 twice = 1. Excess 2.
    check("crossing excess", crossing_excess([1, 1, 0, 0], np.array([0, 0, 1, 1]), np.array([0, 0, 0, 0])), 2.0)
    # Profile: band X at 3 in January to June and 1 in July to December, mean 2: factors 1.5 and 0.5
    prof = pd.DataFrame({"band": "X", "cal_month": np.arange(1, 13), "mean": [3.0] * 6 + [1.0] * 6})
    check("profile factor", list(profile_factor(["X", "X"], [2, 8], prof)), [1.5, 0.5])
    # A clustered draw with p = 0.5 and both sigmas 0 is the plain draw; p = 1 with sigma_datatake 2 and
    # z far above zero clips. Checked on the clip count only: p 0.5 x factor 2.5 = 1.25, 1 clipped, 0.25 lost.
    q = 0.5 * 2.5
    check("clip arithmetic", [int(q > 1), q - 1], [1, 0.25])
    units = {"crossing": np.array([0, 1]), "cellym": np.array([0, 1]), "band": np.array([0, 0]), "labels": ["X"]}
    a = clustered_draw(np.array([0.5, 0.5]), units, {"sigma_datatake": 0.0, "sigma_cell_month": {"X": 0.0}},
                       np.random.default_rng(1))
    rr = np.random.default_rng(1)
    rr.standard_normal(2), rr.standard_normal(2)
    check("clustered draw, sigmas 0", list(a[0]) + [a[1]], list(rr.random(2) < 0.5) + [0])

    print(f"=== {'all passed' if not fails else str(len(fails)) + ' failed: ' + ', '.join(fails)} ===")
    return not fails


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--panel-run", type=Path, help="run folder holding panel/analysis_panel.csv.gz")
    ap.add_argument("--out", type=Path, help="the suite's run folder, shared by its cases")
    ap.add_argument("--case", choices=sorted(CASES))
    ap.add_argument("--replicates", type=int, help="override the case's replicates (timing probes only)")
    ap.add_argument("--seed", type=int, default=20261108)
    ap.add_argument("--clustering", type=Path, help="calibrated effects, for the clustered cases")
    ap.add_argument("--profile", type=Path, help="a band_cycle.csv, for the real-like case")
    ap.add_argument("--null-draws", type=int, help="override [robust] null_draws (calibration and timing)")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--real-excess", action="store_true",
                    help="the archive's own pair excess on --panel-run (crossing_excess of human_positive)")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.out is None:
        sys.exit("refusing: --out is required")
    if a.summarize:
        summarize(a.out)
        return
    if a.panel_run is None or (a.case is None and not a.real_excess):
        sys.exit("refusing: --panel-run and --case (or --real-excess) are required")
    panel_path = a.panel_run / "panel" / "analysis_panel.csv.gz"
    c.require(panel_path)
    cfg = c.load_config()
    cfg = var.apply(cfg, {"robust.null_draws": a.null_draws or cfg["synthetic"]["null_draws"]})
    clustering = json.loads(a.clustering.read_text()) if a.clustering else None
    profile = pd.read_csv(a.profile) if a.profile else None
    a.out.mkdir(parents=True, exist_ok=True)
    logf = open(a.out / f"log_{a.case or 'real_excess'}.txt", "w")

    def log(s):
        print(s)
        logf.write(s + "\n")
        logf.flush()

    if not (a.out / "manifest.json").exists():
        c.write_manifest(a.out, [panel_path])
    raw = pd.read_csv(panel_path, dtype={"esa_id": str, "date": str, "ym": str})
    cfg = var.resolve_years(cfg, raw)
    if a.real_excess:
        # The archive's excess of positive pairs within a pass, on the units the clustered cases draw
        # over: the same computation the calibration of the clustering matched, on this panel.
        df = det.prepare(raw, cfg)
        units = cluster_units(df, cfg)
        ex = crossing_excess(df["human_positive"], units["crossing"], units["cellym"])
        out = {"real_excess": ex, "panel": str(panel_path), "vignettes": len(df),
               "positives": int(df["human_positive"].sum()), "passes": int(units["crossing"].max() + 1),
               "cell_year_months": int(units["cellym"].max() + 1)}
        (a.out / "real_excess.json").write_text(json.dumps(out, indent=2) + "\n")
        log(f"real excess {ex:.4f}; {json.dumps(out)}")
        return
    seed = a.seed + sorted(CASES).index(a.case)
    log(f"{a.case}: panel {len(raw):,} vignettes; seed {seed}; null draws {cfg['robust']['null_draws']}")
    if clustering:
        log(f"{a.case}: clustering {json.dumps(clustering)}")
    run_case(a.case, raw, cfg, a.out, seed, a.replicates, log, clustering, profile)


if __name__ == "__main__":
    main()
