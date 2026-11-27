#!/usr/bin/env python3
"""The analysis panel.

From the wind-joined archive: quality control, the inputs the primary estimate needs, the halves
rule counted on what remains, pass direction, bands and the July-to-June year. Settings come from
config.toml; the rules are the study design's: quality control, data completeness, what is measured.

    python analysis/seasonal/build_panel.py --selftest
    python analysis/seasonal/build_panel.py --run-dir runs/<run>

ENSO and IOD labels key on the year-month alone, so the climate stage builds them per year-month.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

WIND = c.DERIVED / "metadata_wind.csv.gz"
WIND_PROV = c.DERIVED / "metadata_wind.provenance.csv"

COLS = ["esa_id", "lat", "lon", "human_validated", "human_positive", "model_positive", "model_confidence",
        "ipf", "oswEcmwfWindSpeed", "oswEcmwfWindDirection", "oswWindSpeed", "oswNrcs", "oswIncidenceAngle"]


def parse_ids(esa_id):
    # the vignette's time is read from esa_id, not from the database's datetime, which for some rows is the product's start
    return pd.DataFrame({
        "platform": esa_id.str.slice(0, 3),
        "subswath": esa_id.str.slice(4, 7).str.upper(),
        "pol": esa_id.str.slice(12, 14).str.upper(),
        "date": esa_id.str.slice(15, 23),
        "utc_hour": esa_id.str.slice(24, 26).astype(int) + esa_id.str.slice(26, 28).astype(int) / 60
                    + esa_id.str.slice(28, 30).astype(int) / 3600,
    }, index=esa_id.index)


def quality_control(df, cfg):
    """Masks, in the order applied: polarisation, NRCS floor, then each required input."""
    q = cfg["qc"]
    steps = {"polarisation": ~df["pol"].isin(q["exclude_polarisation"]),
             # a missing NRCS is not below the floor; completeness drops it next
             "nrcs_floor": ~(df["oswNrcs"] < q["nrcs_floor_db"])}
    for col in cfg["completeness"]["required"]:
        steps[f"missing_{col}"] = df[col].notna()
    keep = pd.Series(True, index=df.index)
    dropped = {}
    for name, ok in steps.items():
        dropped[name] = keep & ~ok
        keep &= ok
    return keep, pd.DataFrame(dropped)


def dropped_positives(dropped, positive):
    """Confirmed positives each quality-control step removes (dropped: quality_control's table)."""
    p = positive.to_numpy(bool)
    return {k: int((v.to_numpy(bool) & p).sum()) for k, v in dropped.items()}


def local_solar_time(utc_hour, lon):
    return (utc_hour + lon / 15.0) % 24.0


def pass_direction(lst, cfg):
    return np.where(lst < cfg["pass_direction"]["lst_split_hour"], "descending", "ascending")


def platform_days(daily, mode):
    """The (date, platform) rows a day is expected to hold. "present": the platforms with a vignette
    that day. "span": every platform on every date of the archive between its first and last
    vignette, a date without its vignettes counting 0. A gap inside a platform's span, a harvest gap
    or an outage, then shortens the day instead of passing as the platform not flying."""
    if mode == "present":
        return daily
    if mode != "span":
        raise ValueError(f"unknown expected_platforms {mode}")
    dates = np.sort(daily["date"].unique())
    span = daily.groupby("platform")["date"].agg(["min", "max"])
    idx = pd.MultiIndex.from_tuples([(d, p) for p, r in span.iterrows()
                                     for d in dates[(dates >= r["min"]) & (dates <= r["max"])]],
                                    names=["date", "platform"])
    return daily.set_index(["date", "platform"]).reindex(idx, fill_value=0).reset_index()


def typical_daily(daily, over):
    """Median daily count per platform, over days that platform flew, per calendar or year-month."""
    key = {"calendar_month": "cal_month", "year_month": "ym"}[over]
    return daily.groupby(["platform", key])["n"].transform("median")


def halves(ids, keep, cfg, over=None):
    """Usable days per half-month. A day is usable when the vignettes kept that day reach the share
    of what its platforms usually give, summed over the platforms flying that day. Each day counts once."""
    cc = cfg["completeness"]
    over = over or cc["typical_over"]
    daily = (ids[["date", "platform"]].assign(k=keep.to_numpy())
             .groupby(["date", "platform"]).agg(n=("k", "size"), k=("k", "sum")).reset_index())
    daily = platform_days(daily, cc["expected_platforms"])
    daily["ym"] = daily["date"].str.slice(0, 6)
    daily["cal_month"] = daily["date"].str.slice(4, 6)
    # typical over the days a platform flew; a day expected but empty takes its platform's typical
    flew = daily["n"] > 0
    key = {"calendar_month": "cal_month", "year_month": "ym"}[over]
    tmap = daily[flew].assign(t=typical_daily(daily[flew], over)).groupby(["platform", key])["t"].first()
    daily["typical"] = tmap.reindex(pd.MultiIndex.from_frame(daily[["platform", key]])).to_numpy()
    if daily["typical"].isna().any():
        raise ValueError("a platform is expected on a day of a month in which it never flew")
    day = daily.groupby("date").agg(k=("k", "sum"), expected=("typical", "sum"))
    day["usable"] = day["k"] >= cc["usable_day_share"] * day["expected"]
    day["ym"] = day.index.str.slice(0, 6)
    day["half"] = np.where(day.index.str.slice(6, 8).astype(int) <= 15, "h1", "h2")
    h = (day[day["usable"]].groupby(["ym", "half"]).size().unstack(fill_value=0)
         .reindex(index=sorted(day["ym"].unique()), columns=["h1", "h2"], fill_value=0))
    h["keep"] = (h["h1"] >= cc["min_usable_days_per_half"]) & (h["h2"] >= cc["min_usable_days_per_half"])
    return h


def assign_band(lat, cfg):
    e = cfg["bands"]["edges"]
    labels = [f"{a}to{b}" for a, b in zip(e[:-1], e[1:])]
    return pd.cut(lat, bins=e, labels=labels, right=False).astype("string")


def first_july_of(ym):
    """Year 1 starts in the first July at or after the earliest year-month (YYYYMM); the months
    before it are year 0."""
    first = min(ym)
    y, m = int(first[:4]), int(first[4:6])
    return y if m <= 7 else y + 1


def july_june_year(cal_year, cal_month, first_july):
    return np.where(cal_month >= 7, cal_year, cal_year - 1) - first_july + 1


def reviewed_fractions(df):
    """Per year-month: reviewed share of all vignettes, and of the model's positives."""
    g = df.assign(rev_mp=df["human_validated"] & df["model_positive"]).groupby("ym")
    t = g.agg(n=("esa_id", "size"), n_reviewed=("human_validated", "sum"),
              n_model_pos=("model_positive", "sum"), n_reviewed_model_pos=("rev_mp", "sum"),
              n_positive=("human_positive", "sum"))
    t["reviewed_frac_all"] = t["n_reviewed"] / t["n"]
    t["reviewed_frac_model_pos"] = t["n_reviewed_model_pos"] / t["n_model_pos"]
    return t


def build_panel(raw, cfg):
    """raw: the wind-joined archive. Returns the panel and the tables the report needs."""
    df = pd.concat([raw, parse_ids(raw["esa_id"])], axis=1)
    df["ym"] = df["date"].str.slice(0, 6)
    keep, dropped = quality_control(df, cfg)
    by_ym = dropped.groupby(df["ym"]).sum().astype(int)
    by_ym.insert(0, "n", df.groupby("ym").size())
    by_ym["kept"] = keep.groupby(df["ym"]).sum()

    h = halves(df, keep, cfg)
    usable = set(h.index[h["keep"]])
    df["lst"] = local_solar_time(df["utc_hour"], df["lon"])
    df["pass_direction"] = pass_direction(df["lst"], cfg)
    df["band"] = assign_band(df["lat"], cfg)
    df["cal_year"] = df["date"].str.slice(0, 4).astype(int)
    df["cal_month"] = df["date"].str.slice(4, 6).astype(int)
    # the origin from the first kept month, unless the config fixes it
    fj = cfg["years"]["first_july"]
    fj = first_july_of(sorted(usable)) if fj == "data" else int(fj)
    df["jj_year"] = july_june_year(df["cal_year"], df["cal_month"], fj)

    in_months = keep & df["ym"].isin(usable)
    e = cfg["bands"]["edges"]
    outside = {"south": in_months & (df["lat"] < e[0]), "north": in_months & (df["lat"] >= e[-1])}
    panel = df[in_months & df["band"].notna()].drop(columns=["pol", "utc_hour"]).reset_index(drop=True)
    rev = reviewed_fractions(df[keep & df["band"].notna()])
    rev["usable"] = rev.index.isin(usable)
    tables = {"drops_by_ym": by_ym, "halves": h, "reviewed": rev, "first_july": fj,
              "outside": {k: (int(v.sum()), int(df.loc[v, "human_positive"].sum())) for k, v in outside.items()},
              "lst_all": df.loc[keep, ["lst", "lat", "band"]]}
    return panel, tables


def datatake_check(df):
    """Consecutive imagettes of one datatake: latitude rises on an ascending pass, falls on a descending one."""
    p = df["esa_id"].str.split("-", expand=True)
    x = pd.DataFrame({"dtk": p[0] + "_" + p[7], "img": p[8].astype(int), "lat": df["lat"].to_numpy(),
                      "asc": (df["pass_direction"] == "ascending").to_numpy()}).sort_values(["dtk", "img"])
    g = x.groupby("dtk")
    pair = (g["img"].diff() == 1) & g["lat"].diff().notna()
    agree = (g["lat"].diff() > 0) == x["asc"]
    return int(pair.sum()), int((pair & ~agree).sum())


def selftest():
    cfg = c.load_config()
    fails = []

    def check(name, got, want):
        ok = got == want
        print(f"  {name}: {'PASS' if ok else 'FAIL'}" + ("" if ok else f" (got {got}, want {want})"))
        if not ok:
            fails.append(name)

    # 00:00 UTC at 90E is 06 LST, morning, descending; 06:00 UTC at 180 is 18 LST, ascending;
    # 23:00 UTC at 15E wraps to 00 LST; 20:00 UTC at 30W is 18 LST
    lst = local_solar_time(pd.Series([0.0, 6.0, 23.0, 20.0]), pd.Series([90.0, 180.0, 15.0, -30.0]))
    check("local solar time", [round(v, 6) for v in lst], [6.0, 18.0, 0.0, 18.0])
    check("pass direction", list(pass_direction(lst, cfg)), ["descending", "ascending", "descending", "ascending"])

    # edges [-60..60], left-closed: -60 is in the first band, 60 and -60.1 are outside, -0.1 is -15to0
    b = assign_band(pd.Series([-60.0, -60.1, -0.1, 0.0, 59.9, 60.0]), cfg)
    check("bands", [None if pd.isna(v) else v for v in b], ["-60to-45", None, "-15to0", "0to15", "45to60", None])

    # July 2021 starts year 1; June 2022 still year 1; July 2022 year 2; May 2021 year 0
    check("july-june year", list(july_june_year(np.array([2021, 2022, 2022, 2021]), np.array([7, 6, 7, 5]), 2021)),
          [1, 1, 2, 0])
    # Origin from the data. First month May 2021: year 1 from July 2021. January 2019: July 2019, with
    # January to June 2019 year 0. July 2019 itself: July 2019, no year 0. August 2019: July 2020.
    check("first july from the data", [first_july_of(["202110", "202105"]), first_july_of(["201901"]),
                                       first_july_of(["201907"]), first_july_of(["201908"])],
          [2021, 2019, 2019, 2020])
    # With 2019: January 2019 year 0, July 2019 year 1, June 2021 year 2, July 2021 year 3
    check("july-june year from 2019", list(july_june_year(np.array([2019, 2019, 2021, 2021]), np.array([1, 7, 6, 7]), 2019)),
          [0, 1, 2, 3])

    # Five vignettes, one dropped by each step in turn: HH, NRCS -23 dB, NRCS missing, ECMWF missing
    q = pd.DataFrame({"pol": ["HH", "VV", "VV", "VV", "VV"], "oswNrcs": [-10, -23, np.nan, -10, -10],
                      "oswEcmwfWindSpeed": [5, 5, 5, np.nan, 5]})
    keep, dropped = quality_control(q, cfg)
    check("qc kept", list(keep), [False, False, False, False, True])
    check("qc counts", dropped.sum().to_dict(), {"polarisation": 1, "nrcs_floor": 1,
                                                 "missing_oswEcmwfWindSpeed": 1, "missing_oswNrcs": 1})
    # Positives on the first, second and fifth: the HH one and the -23 dB one are dropped, the fifth kept
    check("qc positives", dropped_positives(dropped, pd.Series([True, True, False, False, True])),
          {"polarisation": 1, "nrcs_floor": 1, "missing_oswEcmwfWindSpeed": 0, "missing_oswNrcs": 0})

    # Halves. Jan 2022, days 01 02 16 17. s1a gives 10 a day on all four, s1b 10 on 01 and 16.
    # Typical: s1a 10, s1b 10. Expected per day: 20, 10, 20, 10; all kept, so every day usable,
    # two per half. The old per-platform count gave 3 in each half (days 01 and 16 twice).
    # "present" pinned: the expected counts below are worked for it (the baseline is "span")
    small = dict(cfg, completeness=dict(cfg["completeness"], min_usable_days_per_half=2, expected_platforms="present"))
    rows = [(d, "s1a") for d in ["20220101", "20220102", "20220116", "20220117"] for _ in range(10)]
    rows += [(d, "s1b") for d in ["20220101", "20220116"] for _ in range(10)]
    ids = pd.DataFrame(rows, columns=["date", "platform"])
    h = halves(ids, pd.Series(True, index=ids.index), small)
    check("halves, a day counts once", (int(h.loc["202201", "h1"]), int(h.loc["202201", "h2"]),
                                        bool(h.loc["202201", "keep"])), (2, 2, True))
    # Drop 6 of s1a's 10 on 02 Jan: 4 kept against 0.5 * 10 = 5, so 02 Jan is short, h1 = 1, month out
    k = pd.Series(True, index=ids.index)
    k[ids.index[(ids["date"] == "20220102")][:6]] = False
    h = halves(ids, k, small)
    check("halves, a short day", (int(h.loc["202201", "h1"]), bool(h.loc["202201", "keep"])), (1, False))

    # A platform's span. s1a gives 10 a day on 01 02 16 17 Jan; s1b gives 30 on 01 and 17 only.
    # "present": 02 and 16 expect s1a alone (10) and keep 10, usable; two usable days a half, kept.
    # "span": s1b is expected on 02 and 16 too (its span is 01 to 17): expected 40, kept 10, below
    # 0.5 x 40 = 20, short. One usable day a half; with two needed, the month is out.
    rows = [(d, "s1a") for d in ["20220101", "20220102", "20220116", "20220117"] for _ in range(10)]
    rows += [(d, "s1b") for d in ["20220101", "20220117"] for _ in range(30)]
    ids = pd.DataFrame(rows, columns=["date", "platform"])
    all_kept = pd.Series(True, index=ids.index)
    h = halves(ids, all_kept, small)
    check("halves, present", (int(h.loc["202201", "h1"]), int(h.loc["202201", "h2"]), bool(h.loc["202201", "keep"])),
          (2, 2, True))
    span = dict(small, completeness=dict(small["completeness"], expected_platforms="span"))
    h = halves(ids, all_kept, span)
    check("halves, span", (int(h.loc["202201", "h1"]), int(h.loc["202201", "h2"]), bool(h.loc["202201", "keep"])),
          (1, 1, False))

    # Typical over the calendar month pools years: s1a Jan 2022 gives 10 a day, Jan 2023 gives 20,
    # so the calendar-month median of (10,10,20,20) is 15; per year-month it is 10 and 20
    dd = pd.DataFrame({"platform": ["s1a"] * 4, "cal_month": ["01"] * 4,
                       "ym": ["202201", "202201", "202301", "202301"], "n": [10, 10, 20, 20]})
    check("typical, calendar month", list(typical_daily(dd, "calendar_month")), [15.0] * 4)
    check("typical, year-month", list(typical_daily(dd, "year_month")), [10.0, 10.0, 20.0, 20.0])

    # Five vignettes in one month: two model positives, one of them reviewed; two others reviewed.
    # All: 3 / 5 = 0.6. Model positives: 1 / 2 = 0.5
    r = pd.DataFrame({"esa_id": list("abcde"), "ym": ["202301"] * 5,
                      "model_positive": [True, True, False, False, False],
                      "human_validated": [True, False, True, True, False],
                      "human_positive": [True, False, False, False, False]})
    t = reviewed_fractions(r).loc["202301"]
    check("reviewed fractions", (t["reviewed_frac_all"], t["reviewed_frac_model_pos"]), (0.6, 0.5))

    # Datatake 0000aa, imagettes 1 2 3 going north (ascending, agrees); datatake 0000bb, 1 2 going
    # south but labelled ascending (one disagreeing pair). Pairs: 2 + 1 = 3, disagree 1
    dt = pd.DataFrame({"esa_id": ["s1a-wv1-slc-vv-x-y-000001-0000aa-001", "s1a-wv1-slc-vv-x-y-000001-0000aa-002",
                                  "s1a-wv1-slc-vv-x-y-000001-0000aa-003", "s1a-wv1-slc-vv-x-y-000002-0000bb-001",
                                  "s1a-wv1-slc-vv-x-y-000002-0000bb-002"],
                       "lat": [1.0, 2.0, 3.0, 5.0, 4.0], "pass_direction": ["ascending"] * 5})
    check("datatake check", datatake_check(dt), (3, 1))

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
    c.require(WIND, WIND_PROV)
    t0, tick = c.utc_now(), time.time()
    out = a.run_dir / "panel"
    out.mkdir(parents=True, exist_ok=True)

    prov = pd.read_csv(WIND_PROV).set_index("metric")["value"]
    if c.sha256(WIND) != prov["output_wind_sha256"]:
        sys.exit(f"refusing: {WIND.name} does not match its provenance")
    raw = pd.read_csv(WIND, usecols=COLS, dtype={"esa_id": str, "ipf": str})
    print(f"[input] {len(raw):,} vignettes, {time.time() - tick:.0f}s")
    if len(raw) != int(prov["n_clean"]):
        sys.exit(f"refusing: {len(raw):,} rows against n_clean {int(prov['n_clean']):,} in the provenance")
    for col in ["human_validated", "human_positive", "model_positive"]:
        if raw[col].dtype != bool:
            sys.exit(f"refusing: {col} is {raw[col].dtype}, not bool")
    if (raw["oswNrcs"] < -100).any():
        sys.exit("refusing: NRCS below -100 dB, a fill value the join did not clear")

    # Acquisitions run through 31 October 2026, the data cutoff; 1 November is a partial day
    ym = raw["esa_id"].str.slice(15, 21)
    late = ym > "202610"
    print(f"[span] {int(late.sum()):,} vignettes after October 2026 left out")
    raw = raw[~late].reset_index(drop=True)

    panel, tab = build_panel(raw, cfg)
    print(f"[panel] {len(panel):,} vignettes, {int(panel['human_positive'].sum()):,} positives, "
          f"{time.time() - tick:.0f}s")

    # Pass direction from local solar time: two tight LST modes, and the datatake cross-check
    lst = tab["lst_all"]
    mid = int(((panel["lst"] >= 9) & (panel["lst"] < 15)).sum())
    hist = np.histogram(panel["lst"], bins=48, range=(0, 24))[0]
    pairs, disagree = datatake_check(panel)
    print(f"[pass direction] LST in [9,15) h: {mid:,}; datatake pairs {pairs:,}, disagreeing {disagree:,}")
    if mid > 0 or disagree > 1e-4 * pairs:
        sys.exit("refusing: pass direction from local solar time does not hold for this archive")

    # Trace of the halves rule: the baseline, and the two steps back to its first form
    keep_qc, dropped = quality_control(pd.concat([raw, parse_ids(raw["esa_id"])], axis=1), cfg)
    ids = parse_ids(raw["esa_id"])
    req = raw[cfg["completeness"]["required"]].notna().all(axis=1)
    trace = pd.DataFrame({"baseline": tab["halves"]["keep"],
                          "year_month_typical": halves(ids, keep_qc, cfg, "year_month")["keep"],
                          "year_month_no_qc": halves(ids, req, cfg, "year_month")["keep"]})

    panel.to_csv(out / "analysis_panel.csv.gz", index=False, compression="gzip")
    tab["drops_by_ym"].to_csv(out / "drops_by_ym.csv")
    tab["halves"].join(trace.drop(columns="baseline")).to_csv(out / "halves.csv")
    tab["reviewed"].to_csv(out / "reviewed_by_ym.csv")
    pd.DataFrame({"lst_bin_start_h": np.arange(0, 24, 0.5), "n": hist}).to_csv(out / "lst_histogram.csv", index=False)
    lst.groupby("band", dropna=False)["lst"].describe(percentiles=[0.01, 0.5, 0.99]).to_csv(out / "lst_by_band.csv")

    counts = {"n_input": len(raw) + int(late.sum()), "n_after_october_2026": int(late.sum()), "n_span": len(raw)}
    counts.update({f"dropped_{k}": int(v) for k, v in dropped.sum().items()})
    counts.update({f"pos_dropped_{k}": v for k, v in dropped_positives(dropped, raw["human_positive"]).items()})
    counts.update({"n_kept": int(keep_qc.sum()), "n_months": len(trace),
                   **{f"months_kept_{k}": int(v.sum()) for k, v in trace.items()},
                   "n_south_of_edges": tab["outside"]["south"][0], "pos_south_of_edges": tab["outside"]["south"][1],
                   "n_north_of_edges": tab["outside"]["north"][0], "pos_north_of_edges": tab["outside"]["north"][1],
                   "n_panel": len(panel), "pos_panel": int(panel["human_positive"].sum()),
                   "first_july": tab["first_july"], "expected_platforms": cfg["completeness"]["expected_platforms"],
                   "lst_in_9_15": mid, "datatake_pairs": pairs, "datatake_disagree": disagree})
    c.write_provenance(out / "analysis_panel.provenance.csv", {"wind": WIND, "wind_provenance": WIND_PROV},
                       counts, t0)
    for k, v in counts.items():
        print(f"  {k}: {v:,}" if isinstance(v, int) else f"  {k}: {v}")
    print(f"=== done, {time.time() - tick:.0f}s ===")


if __name__ == "__main__":
    main()
