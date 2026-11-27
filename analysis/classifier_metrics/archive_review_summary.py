#!/usr/bin/env python3
"""The classifier and its review over the clean archive, for the Methods.

Over the clean vignettes (data/derived/metadata_clean.csv.gz, the set behind
iws_vignettes_analysed), with the model version read from the raw export by esa_id:

  model_version                 the one model version that classified the archive; more than one
                                among the classified vignettes is refused
  n_classified, n_unclassified  clean vignettes with and without a model score
  per sub-swath (wv1, wv2): model positives, of them reviewed, confirmed (verified positive),
                                verified negative, inconclusive and invalid;
    confirmed_share_<sw>        confirmed over model positives, in per cent
    beside it, not registered:  confirmed over reviewed model positives, and over conclusive ones
                                (verified positive or negative); inconclusive over model positives
  model_positives_reviewed_pct  reviewed model positives over model positives, in per cent
  model_positives_inconclusive_pct
                                model positives with an inconclusive verdict over all model positives,
                                both sub-swaths, in per cent
  model_positives_confirmed_of_conclusive_pct
                                confirmed over the conclusive verdicts on model positives (verified
                                positive or negative), both sub-swaths, in per cent
  reviewed_below_threshold      reviewed vignettes the model scored below its threshold
  confirmed_below_threshold     of them, verified positive

    python analysis/classifier_metrics/archive_review_summary.py --selftest
    python analysis/classifier_metrics/archive_review_summary.py

Writes analysis/classifier_metrics/output/archive_review_summary.csv (metric,value), which the
registry reads behind the audit gate.
"""

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "figures" / "python"))
import _isw_maps as m  # noqa: E402

EXPORT = ROOT / "data" / "metadata_validated.csv.gz"
CLEAN = ROOT / "data" / "derived" / "metadata_clean.csv.gz"
CLEAN_PROV = ROOT / "data" / "derived" / "metadata_clean.provenance.csv"
OUT = ROOT / "analysis" / "classifier_metrics" / "output" / "archive_review_summary.csv"

CLEAN_COLS = ["esa_id", "human_validated", "human_positive", "human_verdict", "model_positive",
              "model_classified"]
VERDICTS = ["verified_positive", "verified_negative", "inconclusive", "invalid"]


def subswath(esa_id):
    return esa_id.str.slice(4, 7)


def review_summary(df):
    """df: clean vignettes (CLEAN_COLS) with model_version ("" where unclassified)."""
    cls = df["model_classified"].eq(True)
    versions = sorted(set(df.loc[cls, "model_version"]))
    if len(versions) != 1 or versions[0] == "":
        raise ValueError(f"classified vignettes carry model versions {versions}, not exactly one")
    if (df.loc[~cls, "model_version"] != "").any():
        raise ValueError("an unclassified vignette carries a model version")
    mp = df["model_positive"].eq(True)
    if (mp & ~cls).any():
        raise ValueError("a model positive without a model score")
    rev = df["human_validated"].eq(True)
    verdict = df["human_verdict"].fillna("")
    if not verdict[rev].isin(VERDICTS).all() or (verdict[~rev] != "").any():
        raise ValueError("verdicts do not match the reviewed flag")
    if not (df["human_positive"].eq(True) == verdict.eq("verified_positive")).all():
        raise ValueError("human_positive and the verified_positive verdict disagree")

    s = {"model_version": versions[0], "n_clean": len(df), "n_classified": int(cls.sum()),
         "n_unclassified": int((~cls).sum())}
    sw = subswath(df["esa_id"])
    for w in ["wv1", "wv2"]:
        g = mp & sw.eq(w)
        n = int(g.sum())
        c = {v: int((g & verdict.eq(v)).sum()) for v in VERDICTS}
        r = int((g & rev).sum())
        s[f"model_positives_{w}"] = n
        s[f"reviewed_{w}"] = r
        s.update({f"{v}_{w}": c[v] for v in VERDICTS})
        s[f"confirmed_share_{w}"] = 100.0 * c["verified_positive"] / n
        s[f"confirmed_of_reviewed_{w}"] = 100.0 * c["verified_positive"] / r
        s[f"confirmed_of_conclusive_{w}"] = (100.0 * c["verified_positive"]
                                             / (c["verified_positive"] + c["verified_negative"]))
        s[f"inconclusive_share_{w}"] = 100.0 * c["inconclusive"] / n
    if sw[mp].isin(["wv1", "wv2"]).sum() != int(mp.sum()):
        raise ValueError("a model positive outside wv1 and wv2")
    s["model_positives"] = int(mp.sum())
    s["model_positives_reviewed"] = int((mp & rev).sum())
    s["model_positives_reviewed_pct"] = 100.0 * int((mp & rev).sum()) / int(mp.sum())
    # The same model positives, both sub-swaths together
    n_inc = sum(s[f"inconclusive_{w}"] for w in ["wv1", "wv2"])
    n_pos = sum(s[f"verified_positive_{w}"] for w in ["wv1", "wv2"])
    n_neg = sum(s[f"verified_negative_{w}"] for w in ["wv1", "wv2"])
    s["model_positives_inconclusive"] = n_inc
    s["model_positives_inconclusive_pct"] = 100.0 * n_inc / int(mp.sum())
    s["model_positives_conclusive"] = n_pos + n_neg
    s["model_positives_confirmed_of_conclusive_pct"] = 100.0 * n_pos / (n_pos + n_neg)
    below = cls & ~mp & rev
    s["reviewed_below_threshold"] = int(below.sum())
    s["confirmed_below_threshold"] = int((below & verdict.eq("verified_positive")).sum())
    s["reviewed_unclassified"] = int((~cls & rev).sum())
    return s


def selftest():
    fails = []

    def check(name, got, want):
        ok = got == want
        print(f"  {name}: {'PASS' if ok else 'FAIL'}" + ("" if ok else f" (got {got}, want {want})"))
        if not ok:
            fails.append(name)

    # Eight vignettes. wv1: four model positives: two verified positive, one inconclusive, one
    # unreviewed. wv2: one model positive, verified negative. Below the threshold: one reviewed
    # positive (wv2), one unreviewed. One unclassified, unreviewed.
    # confirmed_share_wv1 = 2/4 = 50%; of reviewed 2/3; of conclusive 2/2 = 100%. wv2: 0/1 = 0%.
    # Model positives reviewed: 4 of 5 = 80%. Reviewed below threshold 1, confirmed 1.
    df = pd.DataFrame({
        "esa_id": ["s1a-wv1-x"] * 4 + ["s1a-wv2-x"] * 3 + ["s1b-wv1-x"],
        "model_positive": [True, True, True, True, True, False, False, False],
        "model_classified": [True] * 7 + [False],
        "model_version": ["v1"] * 7 + [""],
        "human_validated": [True, True, True, False, True, True, False, False],
        "human_verdict": ["verified_positive", "verified_positive", "inconclusive", None,
                          "verified_negative", "verified_positive", None, None],
        "human_positive": [True, True, False, False, False, True, False, False]})
    s = review_summary(df)
    check("version and counts", (s["model_version"], s["n_classified"], s["n_unclassified"]), ("v1", 7, 1))
    check("confirmed share wv1", (s["confirmed_share_wv1"], round(s["confirmed_of_reviewed_wv1"], 6),
                                  s["confirmed_of_conclusive_wv1"]), (50.0, round(200 / 3, 6), 100.0))
    check("confirmed share wv2", s["confirmed_share_wv2"], 0.0)
    check("reviewed pct", s["model_positives_reviewed_pct"], 80.0)
    # Inconclusive: wv1 1 of 4 = 25%, wv2 0 of 1; overall 1 of 5 = 20%. Conclusive: two verified positive (wv1)
    # and one verified negative (wv2), so 2 of 3 overall.
    check("inconclusive share", (s["inconclusive_share_wv1"], s["inconclusive_share_wv2"],
                                 s["model_positives_inconclusive"], s["model_positives_inconclusive_pct"]),
          (25.0, 0.0, 1, 20.0))
    check("confirmed of conclusive", (s["model_positives_conclusive"],
                                      round(s["model_positives_confirmed_of_conclusive_pct"], 6)), (3, round(200 / 3, 6)))
    check("below threshold", (s["reviewed_below_threshold"], s["confirmed_below_threshold"]), (1, 1))
    two = df.assign(model_version=["v1"] * 6 + ["v2", ""])
    try:
        review_summary(two)
        check("two versions refused", "accepted", "refused")
    except ValueError:
        check("two versions refused", "refused", "refused")
    print(f"=== {'all passed' if not fails else str(len(fails)) + ' failed: ' + ', '.join(fails)} ===")
    return not fails


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    for p in (EXPORT, CLEAN, CLEAN_PROV):
        if not p.exists():
            sys.exit(f"refusing, missing input: {p}")
    t0, tick = datetime.now(timezone.utc), time.time()
    prov = pd.read_csv(CLEAN_PROV).set_index("metric")["value"]
    export_sha = m.sha256_of(EXPORT)
    clean_sha = m.sha256_of_gz_content(CLEAN)
    if export_sha != prov["input_export_sha256"] or clean_sha != prov["output_clean_sha256"]:
        sys.exit("refusing: the clean table does not match its provenance or the current export")
    clean = pd.read_csv(CLEAN, usecols=CLEAN_COLS, dtype={"esa_id": str, "human_verdict": str}, low_memory=False)
    raw = pd.read_csv(EXPORT, usecols=["esa_id", "model_version"], dtype=str, keep_default_na=False)
    df = clean.merge(raw, on="esa_id", how="left", validate="one_to_one")
    if df["model_version"].isna().any():
        sys.exit(f"refusing: {int(df['model_version'].isna().sum()):,} clean vignettes not in the export")
    s = review_summary(df)
    rows = [("run_utc", t0.isoformat(timespec="seconds")), ("elapsed_s", f"{time.time() - tick:.1f}"),
            ("input_export", EXPORT.name), ("input_export_sha256", export_sha),
            ("input_clean", CLEAN.name), ("input_clean_sha256", clean_sha)] + list(s.items())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["metric", "value"]).to_csv(OUT, index=False)
    for k, v in s.items():
        print(f"  {k}: {v:,.4f}" if isinstance(v, float) else f"  {k}: {v:,}" if isinstance(v, int) else f"  {k}: {v}")
    print(f"=== wrote {OUT.relative_to(ROOT)}, {time.time() - tick:.0f}s ===")


if __name__ == "__main__":
    main()
