#!/usr/bin/env python3
"""The clustered synthetic suite on the analysis panel, for the Methods (Testing on synthetic data).

Six values, all at the 90th percentile:

  pair_excess_within_pass    the archive's own excess of positive pairs within a pass (real_excess.json,
                             run_suite.py --real-excess)
  synthetic_null_robust      replicates of null_c in which the gate's composite test (glm_robust) called a
  synthetic_null_replicates  robust cycle, and null_c's replicates
  synthetic_power_p90        the share of reallike_c replicates (the final run's band cycles planted) in
                             which the composite test called one
  synthetic_mda_min, _max    the lowest and highest minimum detectable amplitude over bands, rotation null
                             with Holm (the gate's form), clustered family, from the summary's mda table

The runs are given with --runs, or else listed one per line in analysis/paper_values/synthetic_suite_runs.txt.
Each file read must be in exactly one of the runs, and the runs must share one panel. The audit gate in
build_paper_values.jl then holds each run's panel to the seasonal run's and each run's config, parsed, to
the current config.toml. This never reruns the suite.

    python analysis/seasonal/synthetic/suite_summary.py --selftest
    python analysis/seasonal/synthetic/suite_summary.py [--runs runs/<stamp>_synthetic ...] [--out <file>]

Writes analysis/seasonal/synthetic/output/suite_summary.csv (metric,value), which the registry reads, or
the file given as --out (build_paper_values.jl --reproduce ... --suite-summary <file>).
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
POINTER = ROOT / "analysis" / "paper_values" / "synthetic_suite_runs.txt"
OUT = ROOT / "analysis" / "seasonal" / "synthetic" / "output" / "suite_summary.csv"
PCT = 90
FORM = "glm_robust"                      # the composite as the gate forms it
MDA_FORM = "harmonic_rotation_holm"      # the gate's per-band form
# The files read, by short name. Each case file must be found in exactly one listed run; the summary is the
# results.json beside null_c, where the clustered amplitude cases it summarizes ran (a run of reallike_c alone
# writes a results.json of its own, with no amplitude table).
FILES = {"null": "results_null_c.json", "summary": "results.json", "reallike": "results_reallike_c.json",
         "excess": "real_excess.json"}
BESIDE = {"summary": "null"}


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def composite_count(res, pct=PCT):
    """(robust calls, replicates) of a case's composite at pct, gate form. The rate must be a whole count."""
    v = res["composite"][f"baseline|{FORM}|{pct}"]
    k = v["rate"] * v["n"]
    if abs(k - round(k)) > 1e-9:
        raise ValueError(f"rate {v['rate']} of {v['n']} is not a whole count")
    if v["n"] != res["replicates"]:
        raise ValueError(f"composite n {v['n']} is not the case's {res['replicates']} replicates")
    return int(round(k)), int(v["n"])


def mda_extremes(mda, pct=PCT):
    """Lowest and highest MDA over bands, clustered family, gate form. A bound (a string such as '> 1.0' or
    '<= 0.1') refuses: the article quotes a range of values."""
    pre = f"clustered|{MDA_FORM}|{pct}|"
    v = {k[len(pre):]: x for k, x in mda.items() if k.startswith(pre)}
    if not v:
        raise ValueError(f"no {pre}* entries")
    bad = {b: x for b, x in v.items() if not isinstance(x, (int, float))}
    if bad:
        raise ValueError(f"MDA is given as a bound in {bad}; the range needs values")
    lo, hi = min(v, key=v.get), max(v, key=v.get)
    return (v[lo], lo), (v[hi], hi), len(v)


def selftest():
    fails = []

    def check(name, got, want):
        ok = got == want
        print(f"  {name}: {'PASS' if ok else 'FAIL'}" + ("" if ok else f" (got {got}, want {want})"))
        if not ok:
            fails.append(name)

    def refuses(f):
        try:
            f()
            return "no error"
        except (ValueError, KeyError):
            return "error"

    res = {"replicates": 200, "composite": {"baseline|glm_robust|90": {"rate": 0.0, "n": 200},
                                            "baseline|glm_robust|95": {"rate": 0.015, "n": 200}}}
    check("composite 0 of 200", composite_count(res), (0, 200))
    check("composite 3 of 200 at 95", composite_count(res, 95), (3, 200))
    check("composite refuses n mismatch", refuses(lambda: composite_count({**res, "replicates": 100})), "error")
    m = {"clustered|harmonic_rotation_holm|90|A": 0.175, "clustered|harmonic_rotation_holm|90|B": 0.429,
         "clustered|harmonic_rotation_holm|95|B": 0.9, "clustered|shuffle|90|A": 0.05, "harmonic_rotation_holm|90|A": 0.01}
    check("mda extremes", mda_extremes(m), ((0.175, "A"), (0.429, "B"), 2))
    check("mda refuses a bound", refuses(lambda: mda_extremes({**m, "clustered|harmonic_rotation_holm|90|C": "> 1.0"})),
          "error")
    print(f"=== {'all passed' if not fails else str(len(fails)) + ' failed: ' + ', '.join(fails)} ===")
    return not fails


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--runs", nargs="+", help="the suite's run folders; default: those the pointer lists")
    ap.add_argument("--out", type=Path, default=OUT, help="the summary file; default: " + str(OUT.relative_to(ROOT)))
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    out = a.out if a.out.is_absolute() else Path.cwd() / a.out
    if a.runs:
        runs = [r.rstrip("/") for r in a.runs]
    else:
        if not POINTER.exists():
            sys.exit(f"refusing: no runs given and no pointer at {POINTER}")
        runs = [ln.strip().rstrip("/") for ln in POINTER.read_text().splitlines() if ln.strip()]
    if not runs:
        sys.exit("refusing: no run listed")

    manifests = {}
    for rel in runs:
        man = ROOT / rel / "manifest.json"
        if not man.exists():
            sys.exit(f"refusing: {rel} has no manifest.json")
        manifests[rel] = json.loads(man.read_text())
    panels = {rel: tuple(m["inputs"].values()) for rel, m in manifests.items()}
    if len(set(panels.values())) != 1 or len(next(iter(panels.values()))) != 1:
        sys.exit(f"refusing: the runs do not share one panel: {panels}")

    where, data = {}, {}
    for key, name in FILES.items():
        if key in BESIDE:
            continue
        found = [rel for rel in runs if (ROOT / rel / name).exists()]
        if len(found) != 1:
            sys.exit(f"refusing: {name} is in {len(found)} of the listed runs ({found}); it must be in exactly one")
        where[key] = found[0]
        data[key] = json.loads((ROOT / found[0] / name).read_text())
    for key, other in BESIDE.items():
        f = ROOT / where[other] / FILES[key]
        if not f.exists():
            sys.exit(f"refusing: no {FILES[key]} beside {FILES[other]} in {where[other]}")
        where[key] = where[other]
        data[key] = json.loads(f.read_text())

    null_k, null_n = composite_count(data["null"])
    real_k, real_n = composite_count(data["reallike"])
    (mda_lo, band_lo), (mda_hi, band_hi), n_bands = mda_extremes(data["summary"]["mda"])
    for key in ("null", "reallike"):
        if data[key].get("clustering") is None:
            sys.exit(f"refusing: {FILES[key]} is not a clustered case")
    if data["null"]["clustering"]["sigma_datatake"] != data["reallike"]["clustering"]["sigma_datatake"] or \
            data["null"]["clustering"]["sigma_cell_month"] != data["reallike"]["clustering"]["sigma_cell_month"]:
        sys.exit("refusing: null_c and reallike_c were drawn with different clustering")

    rows = [("run_utc", datetime.now(timezone.utc).isoformat(timespec="seconds")),
            ("n_runs", len(runs)), ("percentile", PCT), ("composite_form", FORM), ("mda_form", MDA_FORM),
            ("panel_sha256", next(iter(panels.values()))[0])]
    for i, rel in enumerate(runs, 1):
        m = manifests[rel]
        rows += [(f"run_{i}", rel), (f"run_{i}_git", m.get("git", "")), (f"run_{i}_config", m.get("config", "")),
                 (f"run_{i}_config_sha256", m.get("config_sha256", "")),
                 (f"run_{i}_manifest_sha256", sha256_of(ROOT / rel / "manifest.json"))]
    for key, name in FILES.items():
        rows += [(f"{key}_run", where[key]), (f"{key}_file", name),
                 (f"{key}_sha256", sha256_of(ROOT / where[key] / name))]
    rows += [("null_robust", null_k), ("null_replicates", null_n),
             ("reallike_robust", real_k), ("reallike_replicates", real_n), ("reallike_power", real_k / real_n),
             ("mda_min", mda_lo), ("mda_min_band", band_lo), ("mda_max", mda_hi), ("mda_max_band", band_hi),
             ("mda_bands", n_bands), ("mda_power", data["summary"]["mda_power"]),
             ("real_excess", data["excess"]["real_excess"]), ("excess_positives", data["excess"]["positives"]),
             ("excess_passes", data["excess"]["passes"]),
             ("sigma_datatake", data["null"]["clustering"]["sigma_datatake"])]
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["metric", "value"]).to_csv(out, index=False)
    for k, v in rows:
        print(f"  {k}: {v}")
    print(f"=== wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out} ===")


if __name__ == "__main__":
    main()
