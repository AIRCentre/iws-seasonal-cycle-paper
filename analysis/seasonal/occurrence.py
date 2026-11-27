#!/usr/bin/env python3
"""Wind-corrected occurrence and its uncertainty.

Occurrence in a unit is its confirmed positives over its effective acquisitions, the sum of d(U10)
over its acquisitions. A rate per year-month, then the mean over years, with the median, the pooled
ratio and the standard error across years beside it. A calendar month needs min_years_per_month.
Units: band x sub-swath x pass direction x calendar month.

The annual harmonic is fitted here because the synthetic cycle case tests recovery by the
estimator; robust.py uses the same function. Amplitude is half the peak-to-trough range of the fitted
harmonic over its mean; phase is the month of its maximum, in (0, 12], 12 being December.

    python analysis/seasonal/occurrence.py --selftest
    python analysis/seasonal/occurrence.py --run-dir runs/<run>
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
import variants as var  # noqa: E402

STRATUM = ["band", "subswath", "pass_direction"]
UNIT = STRATUM + ["cal_month"]
YEAR = "cal_year"  # with cal_month, one year-month


def attach_d(df, dtab, cfg):
    """d for each vignette from its curve and wind bin. A vignette without one is refused."""
    keys = det.CURVE_KEYS[cfg["detectability"]["curves"]] + ["wind_bin"]
    d = df[keys].merge(dtab[keys + ["d"]], on=keys, how="left")["d"].to_numpy()
    missing = int(np.isnan(d).sum())
    if missing:
        raise ValueError(f"{missing:,} vignettes have no d for their curve and wind bin")
    return d


def year_month_rates(df, d, pos="human_positive", unit=UNIT, extra=None, keep_empty=False):
    """Positives over effective acquisitions per unit and year-month. A year-month whose effective
    acquisitions are zero has no rate; it is counted, and dropped unless
    keep_empty (the band estimator's weights count its acquisitions). extra adds expected
    positives (the misses test) to the count; it is a float, so the rate is too."""
    p = df[pos].to_numpy().astype(float) + (0.0 if extra is None else extra)
    t = (df[unit + [YEAR]].assign(pos=p, d=d)
         .groupby(unit + [YEAR], observed=True).agg(n=("d", "size"), positives=("pos", "sum"), effective=("d", "sum"))
         .reset_index())
    zero = t["effective"] <= 0
    if (t.loc[zero, "positives"] > 0).any():
        raise ValueError("a year-month has positives but no effective acquisitions")
    t = t.copy() if keep_empty else t[~zero].copy()
    t["rate"] = t["positives"] / t["effective"].where(~zero)
    return t, int(zero.sum())


def over_years(rates, cfg, unit=UNIT):
    """Per unit: mean, median and pooled ratio over years, and the standard error across years."""
    o = cfg["occurrence"]
    g = rates.groupby(unit, observed=True)
    s = g.agg(n_years=("rate", "size"), mean=("rate", "mean"), median=("rate", "median"),
              sd=("rate", "std"), positives=("positives", "sum"), effective=("effective", "sum")).reset_index()
    s["pooled"] = s["positives"] / s["effective"]
    s["se"] = s["sd"] / np.sqrt(s["n_years"])
    s["half_interval"] = s["se"] * stats.t.ppf(0.5 + o["interval_level"] / 2, s["n_years"] - 1)
    short = s["n_years"] < o["min_years_per_month"]
    return s[~short].drop(columns="sd").reset_index(drop=True), int(short.sum())


def annual_harmonic(summary, cfg, value="mean", stratum=STRATUM):
    """Fit a0 + a cos(wm) + b sin(wm), w = 2 pi / 12, to the monthly values of each stratum by least
    squares. The monthly standard errors are carried through the fit; amplitude and phase intervals
    come from the delta method, with the t-multiplier at the smallest years-per-month of the stratum."""
    level = cfg["occurrence"]["interval_level"]
    rows = []
    for key, g in summary.groupby(stratum, observed=True):
        key = key if isinstance(key, tuple) else (key,)
        m = g["cal_month"].to_numpy(float)
        w = 2 * np.pi * m / 12
        X = np.column_stack([np.ones_like(w), np.cos(w), np.sin(w)])
        y = g[value].to_numpy(float)
        if len(m) < 4:
            rows.append(dict(zip(stratum, key), n_months=len(m)))
            continue
        P = np.linalg.solve(X.T @ X, X.T)
        a0, a, b = P @ y
        cov = P @ np.diag(g["se"].to_numpy(float) ** 2) @ P.T
        R = np.hypot(a, b)
        amp = R / a0
        ga = np.array([-R / a0 ** 2, a / (R * a0), b / (R * a0)])
        gp = np.array([0.0, -b / R ** 2, a / R ** 2]) * 12 / (2 * np.pi)
        phase = (np.arctan2(b, a) * 12 / (2 * np.pi)) % 12
        tm = stats.t.ppf(0.5 + level / 2, int(g["n_years"].min()) - 1)
        se_amp, se_phase = quad_se(ga, cov), quad_se(gp, cov)
        rows.append(dict(zip(stratum, key), n_months=len(m), mean=a0, amplitude=amp, amplitude_se=se_amp,
                         amplitude_half=tm * se_amp, phase=phase if phase > 0 else 12.0,
                         phase_se=se_phase, phase_half=tm * se_phase))
    return pd.DataFrame(rows)


def quad_se(g, cov):
    """sqrt(g' cov g). cov is positive semi-definite, so a negative form is rounding when it is tiny
    against the scale of its terms; anything larger is a defect and refuses."""
    q = g @ cov @ g
    scale = np.abs(g) @ np.abs(cov) @ np.abs(g)
    if q < -1e-9 * max(scale, 1e-300):
        raise ValueError(f"negative variance {q:.3e} in the harmonic fit")
    return np.sqrt(max(q, 0.0))


def phase_gap(p, q):
    d = np.abs(np.asarray(p) - np.asarray(q)) % 12
    return np.minimum(d, 12 - d)


def selftest():
    cfg = c.load_config()
    fails = []

    def check(name, got, want, tol=None):
        ok = (np.allclose(got, want, atol=tol, rtol=0) if tol else got == want)
        print(f"  {name}: {'PASS' if ok else 'FAIL'}" + ("" if ok else f" (got {got}, want {want})"))
        if not ok:
            fails.append(name)

    dtab = pd.DataFrame({"region": "tropics", "subswath": "WV1", "wind_bin": [5, 6], "d": [0.5, 0.0]})
    v = pd.DataFrame({"region": "tropics", "subswath": "WV1", "wind_bin": [5, 6, 5]})
    check("attach d", list(attach_d(v, dtab, cfg)), [0.5, 0.0, 0.5])
    try:
        attach_d(pd.DataFrame({"region": ["tropics"], "subswath": ["WV1"], "wind_bin": [7]}), dtab, cfg)
        check("attach d refuses a missing bin", "no error", "ValueError")
    except ValueError:
        check("attach d refuses a missing bin", "ValueError", "ValueError")

    # 2022: ten vignettes at d = 0.5 with 2 positives: effective 5, rate 2 / 5 = 0.4.
    # 2023: three vignettes at d = 0, no positives: no rate, dropped and counted.
    u = dict(band="0to15", subswath="WV1", pass_direction="ascending", cal_month=5)
    df = pd.DataFrame([dict(u, cal_year=2022, human_positive=i < 2) for i in range(10)]
                      + [dict(u, cal_year=2023, human_positive=False) for _ in range(3)])
    r, dropped = year_month_rates(df, np.array([0.5] * 10 + [0.0] * 3))
    check("year-month rate", (list(r["rate"]), list(r["effective"]), dropped), ([0.4], [5.0], 1))

    # Three years at 0.1, 0.2, 0.3, each 100 effective: mean 0.2, median 0.2, pooled 60/300 = 0.2,
    # sd 0.1, se 0.1/sqrt(3) = 0.0577350, t(0.975, 2) = 4.3026527, half 0.2484138.
    # A second month with two years is below the minimum of three and is dropped.
    rr = pd.DataFrame([dict(u, cal_year=y, rate=x, positives=p, effective=100.0)
                       for y, x, p in [(2022, 0.1, 10), (2023, 0.2, 20), (2024, 0.3, 30)]]
                      + [dict(u, cal_month=6, cal_year=y, rate=0.1, positives=10, effective=100.0) for y in (2022, 2023)])
    s, short = over_years(rr, cfg)
    row = s.iloc[0]
    check("over years", [row["mean"], row["median"], row["pooled"], row["se"], row["half_interval"]],
          [0.2, 0.2, 0.2, 0.0577350, 0.2484138], tol=1e-6)
    check("over years drops short months", (len(s), short), (1, 1))

    # Twelve months of 1 + 0.5 cos(2 pi (m - 3) / 12), each se 0.1, n_years 5. Then a = 0, b = 0.5,
    # a0 = 1: amplitude 0.5, phase 3 (March). X'X = diag(12, 6, 6), so cov = 0.01 diag(1/12, 1/6, 1/6).
    # Amplitude gradient (-0.5, 0, 1): var = 0.25 * 0.01/12 + 0.01/6 = 0.001875, se 0.0433013.
    # Phase gradient (0, -2, 0) * 12/(2 pi): se = 2 * 0.1/sqrt(6) * 1.9098593 = 0.1559393 months.
    # t(0.975, 4) = 2.7764451: halves 0.1202236 and 0.4329570.
    m = np.arange(1, 13)
    h = pd.DataFrame({**{k: u[k] for k in STRATUM}, "cal_month": m, "n_years": 5, "se": 0.1,
                      "mean": 1 + 0.5 * np.cos(2 * np.pi * (m - 3) / 12)})
    f = annual_harmonic(h, cfg).iloc[0]
    check("harmonic", [f["mean"], f["amplitude"], f["phase"], f["amplitude_se"], f["phase_se"],
                       f["amplitude_half"], f["phase_half"]],
          [1.0, 0.5, 3.0, 0.0433013, 0.1559394, 0.1202236, 0.4329570], tol=1e-6)
    # Maximum in December: phase 12, not 0
    h["mean"] = 1 + 0.5 * np.cos(2 * np.pi * m / 12)
    check("harmonic, December", round(annual_harmonic(h, cfg).iloc[0]["phase"], 9), 12.0)
    check("phase gap wraps", list(phase_gap([1, 11.5, 3], [12, 0.5, 9])), [1.0, 1.0, 6.0])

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
    out = a.run_dir / "occurrence"
    out.mkdir(parents=True, exist_ok=True)

    panel = pd.read_csv(panel_path, dtype={"esa_id": str, "date": str, "ym": str})
    cfg = var.resolve_years(cfg, panel)
    df, sel = var.select_panel(panel, cfg)
    del panel
    df = det.prepare(df, cfg)
    d = attach_d(df, pd.read_csv(d_path), cfg)
    rates, no_rate = year_month_rates(df, d)
    summary, short = over_years(rates, cfg)
    harm = annual_harmonic(summary, cfg)
    rates.to_csv(out / "rates_by_year_month.csv", index=False)
    summary.to_csv(out / "occurrence.csv", index=False)
    harm.to_csv(out / "harmonic_by_stratum.csv", index=False)
    counts = {**sel, "n_panel": len(df), "positives": int(df["human_positive"].sum()),
              "effective_total": round(float(d.sum()), 1), "n_vignettes_d0": int((d == 0).sum()),
              "unit_year_months": len(rates), "unit_year_months_no_rate": no_rate,
              "unit_months": len(summary), "unit_months_below_min_years": short,
              "strata": len(harm), "strata_under_4_months": int((harm["n_months"] < 4).sum())}
    c.write_provenance(out / "occurrence.provenance.csv", {"panel": panel_path, "detectability": d_path}, counts, t0)
    for k, v in counts.items():
        print(f"  {k}: {v:,}")
    print(f"=== done, {time.time() - tick:.0f}s ===")


if __name__ == "__main__":
    main()
