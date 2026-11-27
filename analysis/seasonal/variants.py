"""Variants of the baseline settings and the panel selection they imply.

A variant is the baseline config with one or more "table.key" values replaced. The panel a run uses
follows from the config alone, so every stage and the synthetic suite select it the same way.

    python analysis/seasonal/variants.py --selftest
"""

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

# Candidates that change the estimate itself. The others (test form and percentile, rain threshold,
# misses criterion, timing minimum, centers rule) are computed for every candidate inside their stage.
ESTIMATE_CHOICES = {"Panel", "Platforms", "Wind field", "d curves", "d scale", "d uncertainty", "d estimator"}


def apply(cfg, settings):
    """A copy of cfg with each "table.key" in settings replaced. An unknown key refuses: a typo
    would otherwise run the baseline under a variant's name."""
    out = copy.deepcopy(cfg)
    for path, value in settings.items():
        table, key = path.split(".")
        if table not in out or key not in out[table]:
            raise KeyError(f"variant sets {path}, which the baseline config does not have")
        out[table][key] = value
    return out


def variant_list(cfg):
    """(name, choice, settings) for every variant in the config, in file order."""
    return [(name, v["choice"], dict(v["set"])) for name, v in cfg.get("variants", {}).items()]


def estimate_variants(cfg):
    return [v for v in variant_list(cfg) if v[1] in ESTIMATE_CHOICES]


def resolve_years(cfg, panel):
    """A copy of cfg whose [years] first_july is the origin the panel was built with, read back from
    its own columns: cal_year - jj_year + 1 from July, cal_year - jj_year before it. Every stage then
    numbers years as its panel does, whatever subset it takes. A config that names a year must agree."""
    y, m, j = (np.asarray(panel[k]) for k in ("cal_year", "cal_month", "jj_year"))
    fj = np.unique(np.where(m >= 7, y, y - 1) - j + 1)
    if len(fj) != 1:
        raise ValueError(f"the panel's jj_year implies {len(fj)} origins: {fj[:5]}")
    want = cfg["years"]["first_july"]
    if want != "data" and int(want) != int(fj[0]):
        raise ValueError(f"config first_july {want}, but the panel was built from {int(fj[0])}")
    out = copy.deepcopy(cfg)
    out["years"]["first_july"] = int(fj[0])
    return out


def years_with_at_most(df, missing):
    """July-to-June years with at most `missing` of their twelve calendar months absent."""
    g = df.groupby("jj_year")["cal_month"].nunique()
    return sorted(int(y) for y in g.index[g >= 12 - missing])


def select_panel(df, cfg):
    """The rows a run uses, and what each condition dropped. Data completeness: a variant
    that adds an input drops the vignettes lacking it, and counts them."""
    keep = np.ones(len(df), bool)
    counts = {}
    p = cfg["panel"]
    if p["balanced"]:
        if p["balanced_jj_years"] == "max_missing":
            years = years_with_at_most(df, p["balanced_max_missing_months"])
            if not years:
                raise ValueError(f"no July-to-June year with at most {p['balanced_max_missing_months']} "
                                 "months missing in the panel")
            m = df["jj_year"].isin(years).to_numpy()
            counts["balanced_years"] = ",".join(map(str, years))
            counts["balanced_years_gap"] = int(years[-1] - years[0] + 1 != len(years))
        elif isinstance(p["balanced_jj_years"], str):
            raise ValueError(f"unknown balanced_jj_years {p['balanced_jj_years']}")
        else:
            lo, hi = p["balanced_jj_years"]
            m = df["jj_year"].between(lo, hi).to_numpy()
        counts["dropped_outside_balanced_years"] = int((keep & ~m).sum())
        keep &= m
    if p["platforms"] != "all":
        m = df["platform"].isin(p["platforms"]).to_numpy()
        counts["dropped_other_platforms"] = int((keep & ~m).sum())
        keep &= m
    if cfg["wind"]["field"] == "sar_offset_removed":
        m = df["oswWindSpeed"].notna().to_numpy()
        counts["dropped_no_sar_wind"] = int((keep & ~m).sum())
        keep &= m
    elif cfg["wind"]["field"] != "ecmwf":
        raise ValueError(f"unknown wind field {cfg['wind']['field']}")
    counts["kept"] = int(keep.sum())
    return df[keep].reset_index(drop=True), counts


def selftest():
    cfg = c.load_config()
    fails = []

    def check(name, got, want):
        ok = got == want
        print(f"  {name}: {'PASS' if ok else 'FAIL'}" + ("" if ok else f" (got {got}, want {want})"))
        if not ok:
            fails.append(name)

    v = apply(cfg, {"panel.balanced": True})
    check("apply sets the value", v["panel"]["balanced"], True)
    check("apply leaves the baseline alone", cfg["panel"]["balanced"], False)
    try:
        apply(cfg, {"panel.balance": True})
        check("apply refuses an unknown key", "no error", "KeyError")
    except KeyError:
        check("apply refuses an unknown key", "KeyError", "KeyError")
    # every variant in the file must name keys the baseline has
    for name, _, s in variant_list(cfg):
        apply(cfg, s)
    check("every variant applies", True, True)
    # the 13 analysis choices, each with at least one candidate besides the baseline
    choices = {ch for _, ch, _ in variant_list(cfg)}
    check("13 choices in the config", len(choices), 13)

    # Five vignettes: jj years 1, 2, 5, 6, 3; platforms s1a, s1b, s1a, s1a, s1c; SAR wind missing in
    # the third. Balanced (years 2-5) keeps rows 2, 3, 5; S1A only then keeps row 3; SAR wind then
    # drops row 3 too.
    df = pd.DataFrame({"jj_year": [1, 2, 5, 6, 3], "platform": ["s1a", "s1b", "s1a", "s1a", "s1c"],
                       "oswWindSpeed": [5.0, 6.0, np.nan, 7.0, 8.0]})
    yrs = {"panel.balanced": True, "panel.balanced_jj_years": [2, 5]}
    s, n = select_panel(df, apply(cfg, yrs))
    check("balanced", (list(s["jj_year"]), n["dropped_outside_balanced_years"]), ([2, 5, 3], 2))
    s, n = select_panel(df, apply(cfg, {**yrs, "panel.platforms": ["s1a"]}))
    check("balanced, S1A", (list(s["jj_year"]), n["dropped_other_platforms"]), ([5], 2))
    s, n = select_panel(df, apply(cfg, {**yrs, "panel.platforms": ["s1a"],
                                        "wind.field": "sar_offset_removed"}))
    check("balanced, S1A, SAR wind", (len(s), n["dropped_no_sar_wind"]), (0, 1))
    s, n = select_panel(df, cfg)
    check("baseline keeps all", n["kept"], 5)

    # At most 0 missing (every month present). Year 1 holds months 1 to 11, years 2 and 3 all twelve,
    # year 4 months 7 to 12: years 2 and 3, no gap, their 24 rows kept. Then year 2 loses May: 1 (now
    # with December) and 3; a gap.
    rows = ([(1, mo) for mo in range(1, 12)] + [(y, mo) for y in (2, 3) for mo in range(1, 13)]
            + [(4, mo) for mo in range(7, 13)])
    cy = pd.DataFrame(rows, columns=["jj_year", "cal_month"]).assign(platform="s1a", oswWindSpeed=5.0)
    m0 = {"panel.balanced": True, "panel.balanced_jj_years": "max_missing", "panel.balanced_max_missing_months": 0}
    s, n = select_panel(cy, apply(cfg, m0))
    check("complete years", (n["balanced_years"], n["balanced_years_gap"], len(s)), ("2,3", 0, 24))
    cy2 = pd.concat([cy[~((cy["jj_year"] == 2) & (cy["cal_month"] == 5))],
                     pd.DataFrame({"jj_year": [1], "cal_month": [12], "platform": "s1a", "oswWindSpeed": 5.0})])
    s, n = select_panel(cy2, apply(cfg, m0))
    check("complete years, a gap", (n["balanced_years"], n["balanced_years_gap"]), ("1,3", 1))
    # At most 2 missing. Year 1 of cy holds 11 months, years 2 and 3 twelve, year 4 six:
    # 1, 2, 3, the 11 + 24 = 35 rows. Year 2 then losing April and May too (9 left in cy3): 1 and 3, a
    # gap. Year 1 losing a second and third month (9 left) drops it as well: 3 alone, no gap.
    m2 = {"panel.balanced": True, "panel.balanced_jj_years": "max_missing", "panel.balanced_max_missing_months": 2}
    s, n = select_panel(cy, apply(cfg, m2))
    check("at most 2 missing", (n["balanced_years"], n["balanced_years_gap"], len(s)), ("1,2,3", 0, 35))
    cy3 = cy2[~((cy2["jj_year"] == 2) & cy2["cal_month"].isin([4, 6]))]
    s, n = select_panel(cy3, apply(cfg, m2))
    check("at most 2 missing, year 2 with 9", (n["balanced_years"], n["balanced_years_gap"]), ("1,3", 1))
    cy4 = cy3[~((cy3["jj_year"] == 1) & cy3["cal_month"].isin([1, 2, 3]))]
    s, n = select_panel(cy4, apply(cfg, m2))
    check("at most 2 missing, year 1 with 9", (n["balanced_years"], n["balanced_years_gap"]), ("3", 0))
    try:
        select_panel(cy, apply(cfg, {"panel.balanced": True, "panel.balanced_jj_years": "complete"}))
        check("an unknown balanced mode refuses", "no error", "ValueError")
    except ValueError:
        check("an unknown balanced mode refuses", "ValueError", "ValueError")

    # Origin read back from the panel. May 2021 year 0, July 2021 year 1, June 2022 year 1: 2021.
    py = pd.DataFrame({"cal_year": [2021, 2021, 2022], "cal_month": [5, 7, 6], "jj_year": [0, 1, 1]})
    check("resolve years", resolve_years(cfg, py)["years"]["first_july"], 2021)
    check("resolve years leaves the config alone", cfg["years"]["first_july"], "data")
    for name, bad_cfg, bad_panel in [("a config year that disagrees", apply(cfg, {"years.first_july": 2020}), py),
                                     ("two origins", cfg, py.assign(jj_year=[0, 2, 1]))]:
        try:
            resolve_years(bad_cfg, bad_panel)
            check(f"resolve years refuses {name}", "no error", "ValueError")
        except ValueError:
            check(f"resolve years refuses {name}", "ValueError", "ValueError")

    print(f"=== {'all passed' if not fails else str(len(fails)) + ' failed: ' + ', '.join(fails)} ===")
    return not fails


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
    sys.exit(__doc__)
