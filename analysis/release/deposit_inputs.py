#!/usr/bin/env python3
"""Turn the deposited tables into the input files the analysis stages read.

The stages read the tables of the archive export, the Level-2 wind join and the IMERG rain join. The deposit carries the same fields, one row per analyzed vignette, under
readable names. This writes them back under the names, columns and row order the stages expect,
so the stages run unchanged:

  data/derived/metadata_clean.csv.gz   positions, time, verdicts, model score
  data/derived/metadata_wind.csv.gz    the clean columns plus the Level-2 fields the panel reads
  data/derived/metadata_rain.csv.gz    the IMERG fields
  data/metadata_validated.csv.gz       esa_id and model_version only (read by the review summary)
  data/ISW_literature_spatial_coverage.xlsx
                                       the literature sheet, at the column positions the stages read

each table with the provenance sidecar its readers check (input and output SHA-256, row counts).
Values are copied as text, so a stage parses the numbers the original run parsed. Each derived
field comes from a deposited one: the review flag from the verdict, the classified flag from the
score, the time from esa_id, the pulled-month flag from the rain fields being present. Each of those
holds on every row of the deposit.

    python analysis/release/deposit_inputs.py --deposit <folder with vignettes.csv.gz>
    python analysis/release/deposit_inputs.py --deposit <folder> --check-panel runs/<stamp>_<label>
    python analysis/release/deposit_inputs.py --selftest

--target names the folder to write into (default: this repository). It refuses a folder holding
data/MANIFEST.tsv, which marks the source tree of the original analysis, and it overwrites only
files it wrote itself. --check-panel compares a panel built from these files with the deposit's
in_seasonal_panel, row for row, and exits 1 on any disagreement.
"""

import argparse
import gzip
import hashlib
import io
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CHUNK = 1_000_000
STAMP = ".from_deposit"

VERDICT = {"positive": "verified_positive", "negative": "verified_negative",
           "inconclusive": "inconclusive", "invalid": "invalid", "not reviewed": ""}

CLEAN_COLS = ["esa_id", "lat", "lon", "datetime", "human_validated", "human_positive", "human_verdict",
              "model_positive", "model_classified", "model_confidence"]
# The join's own column order, less the Level-2 fields no stage reads, so a stage that reads
# these columns gets them in the order it expects.
WIND_COLS = CLEAN_COLS + ["ipf", "oswIncidenceAngle", "oswWindSpeed", "oswEcmwfWindSpeed",
                          "oswEcmwfWindDirection", "oswNrcs"]
LEVEL2 = {"ipf": "ipf_version", "oswIncidenceAngle": "incidence_angle", "oswWindSpeed": "sar_wind_speed_10m",
          "oswEcmwfWindSpeed": "ecmwf_wind_speed_10m", "oswEcmwfWindDirection": "ecmwf_wind_direction_10m",
          "oswNrcs": "nrcs_db"}
RAIN = {"rain_mean": "imerg_rain_mean", "rain_max": "imerg_rain_max", "rain_center": "imerg_rain_center",
        "n_valid": "imerg_cells_valid", "n_cells": "imerg_cells"}
RAIN_COLS = ["esa_id"] + list(RAIN) + ["rain_matched", "rain_month_pulled"]

SHEET = "ISW Literature Coverage"
# Row 2 of the corpus workbook. The stages read columns by position (A, B, C, F, G, H to M), so the
# columns the deposit leaves out stay in place, empty.
LIT_HEADER = ["Paper ID", "Authors", "Year Published", "Title", "Journal", "Study Region Description",
              "Ocean Basin", "Lat Min DD", "Lat Max DD", "Lon Min DD", "Lon Max DD", "Site Lat DD",
              "Site Lon DD", "Period Start", "Period End", "Notes", "DOI", "Files", "Methods / Instruments"]
LIT_GROUPS = {1: "PAPER", 8: "STUDY AREA — WGS84 BOUNDING BOX (decimal °)", 12: "PRIMARY SITE",
              14: "TEMPORAL COVERAGE", 16: "REMARKS", 18: "FILES", 19: "METHODS & HAZARD"}
LIT_FROM = {"Paper ID": "paper_id", "Authors": "authors", "Year Published": "year_published", "Title": "title",
            "Journal": "journal", "Study Region Description": "study_region", "Ocean Basin": "ocean_basin",
            "Lat Min DD": "lat_min", "Lat Max DD": "lat_max", "Lon Min DD": "lon_min", "Lon Max DD": "lon_max",
            "Site Lat DD": "site_lat", "Site Lon DD": "site_lon", "DOI": "doi"}
NUMERIC = {"Paper ID", "Year Published", "Lat Min DD", "Lat Max DD", "Lon Min DD", "Lon Max DD",
           "Site Lat DD", "Site Lon DD"}


class Refused(SystemExit):
    pass


def refuse(msg):
    raise Refused(f"refusing: {msg}")


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def sha_content(path):
    # the readers key a .gz on its decompressed bytes; the container carries a write time
    h = hashlib.sha256()
    with gzip.open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9   # bytes on macOS (kilobytes on Linux)


# ---------------------------------------------------------------- the mapping, one chunk at a time

def clean_part(v):
    verdict = v["expert_verdict"]
    unknown = set(verdict) - set(VERDICT)
    if unknown:
        refuse(f"verdicts the stages do not know: {sorted(unknown)}")
    d = v["esa_id"].str.extract(r"-(\d{8})t(\d{6})-")
    if d.isna().any().any():
        refuse("an esa_id without a start time")
    stamp = (v["acquisition_time_utc"].str.replace("T", " ", regex=False).str.replace("Z", "+00:00", regex=False))
    from_id = (d[0].str[:4] + "-" + d[0].str[4:6] + "-" + d[0].str[6:8] + " "
               + d[1].str[:2] + ":" + d[1].str[2:4] + ":" + d[1].str[4:6] + "+00:00")
    if not (stamp == from_id).all():
        refuse("acquisition_time_utc is not the start time in esa_id")
    tf = lambda b: b.map({True: "True", False: "False"})   # noqa: E731
    return pd.DataFrame({
        "esa_id": v["esa_id"], "lat": v["latitude"], "lon": v["longitude"], "datetime": stamp,
        "human_validated": tf(verdict != "not reviewed"), "human_positive": tf(verdict == "positive"),
        "human_verdict": verdict.map(VERDICT),
        # the export gave an unscored vignette model_positive False
        "model_positive": tf(v["model_label"] == "positive"),
        "model_classified": tf(v["model_score"] != ""), "model_confidence": v["model_score"],
    })


def wind_part(v, clean):
    w = clean.copy()
    for col, dep in LEVEL2.items():
        w[col] = v[dep]
    return w[WIND_COLS]


def rain_part(v):
    r = pd.DataFrame({"esa_id": v["esa_id"], **{k: v[d] for k, d in RAIN.items()}})
    filled = (r[list(RAIN)] != "")
    pulled = filled.all(axis=1)
    if not (pulled == filled.any(axis=1)).all():
        refuse("a vignette with some rain fields and not others")
    if not ((v["imerg_rain_class"] != "") == pulled).all():
        refuse("the rain class and the rain fields disagree on which vignettes IMERG covers")
    flag = pulled.map({True: "True", False: "False"})
    # every vignette of a pulled month matched in the join, so matched and pulled are one flag
    return r.assign(rain_matched=flag, rain_month_pulled=flag)


def write_part(fh, df, first):
    df.to_csv(fh, index=False, header=first, lineterminator="\n")


def gz_writer(path):
    raw = open(path, "wb")
    gz = gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=6)
    return raw, gz, io.TextIOWrapper(gz, encoding="utf-8", newline="")


# ---------------------------------------------------------------- literature

def write_literature(src, path):
    import openpyxl
    lit = pd.read_csv(src, dtype=str, keep_default_na=False)
    missing = [c for c in LIT_FROM.values() if c not in lit.columns]
    if missing:
        refuse(f"literature_study_regions.csv lacks {missing}")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = SHEET
    for col, label in LIT_GROUPS.items():
        ws.cell(row=1, column=col, value=label)
    for j, h in enumerate(LIT_HEADER, 1):
        ws.cell(row=2, column=j, value=h)

    def cell(h, text):
        if text == "":
            return None
        if h in NUMERIC:
            x = float(text)
            return int(x) if x.is_integer() and h in ("Paper ID", "Year Published") else x
        return text

    for i, rec in enumerate(lit.to_dict("records"), 3):
        for j, h in enumerate(LIT_HEADER, 1):
            if h in LIT_FROM:
                ws.cell(row=i, column=j, value=cell(h, rec[LIT_FROM[h]]))
    wb.save(path)
    return len(lit), lit["paper_id"].nunique()


# ---------------------------------------------------------------- the run

def guard(target):
    if (target / "data" / "MANIFEST.tsv").exists():
        refuse(f"{target} holds data/MANIFEST.tsv, the mark of the original analysis tree; reproduce into a fresh copy")
    derived = target / "data" / "derived"
    if derived.exists() and any(derived.iterdir()) and not (derived / STAMP).exists():
        refuse(f"{derived} holds files this script did not write")


def provenance(path, rows):
    pd.DataFrame(rows, columns=["metric", "value"]).to_csv(path, index=False, lineterminator="\n")


def load(deposit, target):
    t0, tick = datetime.now(timezone.utc), time.time()
    vig, lit = deposit / "vignettes.csv.gz", deposit / "literature_study_regions.csv"
    for p in (vig, lit):
        if not p.is_file():
            refuse(f"missing deposited table: {p}")
    guard(target)
    data, derived = target / "data", target / "data" / "derived"
    derived.mkdir(parents=True, exist_ok=True)
    (derived / STAMP).write_text("written by analysis/release/deposit_inputs.py from the deposited tables\n")

    out = {"clean": derived / "metadata_clean.csv.gz", "wind": derived / "metadata_wind.csv.gz",
           "rain": derived / "metadata_rain.csv.gz", "export": data / "metadata_validated.csv.gz"}
    handles = {k: gz_writer(p) for k, p in out.items()}
    n = {"rows": 0, "validated": 0, "positive": 0, "model_positive": 0, "classified": 0, "with_ecmwf": 0,
         "with_ecmwf_and_nrcs": 0, "pulled": 0, "panel": 0}
    versions, months = set(), set()
    first = True
    reader = pd.read_csv(vig, dtype=str, keep_default_na=False, chunksize=CHUNK)
    for i, v in enumerate(reader):
        cl = clean_part(v)
        wi = wind_part(v, cl)
        ra = rain_part(v)
        ex = pd.DataFrame({"esa_id": v["esa_id"], "model_version": v["model_version"]})
        for k, df in (("clean", cl), ("wind", wi), ("rain", ra), ("export", ex)):
            write_part(handles[k][2], df, first)
        first = False
        n["rows"] += len(v)
        n["validated"] += int((cl["human_validated"] == "True").sum())
        n["positive"] += int((cl["human_positive"] == "True").sum())
        n["model_positive"] += int((cl["model_positive"] == "True").sum())
        n["classified"] += int((cl["model_classified"] == "True").sum())
        n["with_ecmwf"] += int((wi["oswEcmwfWindSpeed"] != "").sum())
        n["with_ecmwf_and_nrcs"] += int(((wi["oswEcmwfWindSpeed"] != "") & (wi["oswNrcs"] != "")).sum())
        pulled = ra["rain_month_pulled"] == "True"
        n["pulled"] += int(pulled.sum())
        n["panel"] += int((v["in_seasonal_panel"] == "True").sum())
        versions |= set(v["model_version"]) - {""}
        months |= set(v.loc[pulled, "esa_id"].str.slice(15, 21))
        if time.time() - tick > 30:
            print(f"[vignettes] {n['rows']:,} rows, {time.time() - tick:.0f}s", flush=True)
    for raw, gz, fh in handles.values():
        fh.close()
        gz.close()
        raw.close()
    if n["rows"] == 0:
        refuse("vignettes.csv.gz holds no rows")
    if len(versions) != 1:
        refuse(f"the classified vignettes carry {len(versions)} model versions")
    first_m, last_m = min(months), max(months)
    span = pd.period_range(f"{first_m[:4]}-{first_m[4:]}", f"{last_m[:4]}-{last_m[4:]}", freq="M")
    if len(span) != len(months):
        refuse(f"IMERG months are not contiguous: {len(months)} months between {first_m} and {last_m}")
    t_rows = time.time() - tick

    n_regions, n_papers = write_literature(lit, data / "ISW_literature_spatial_coverage.xlsx")

    sha = {k: sha_content(p) for k, p in out.items()}
    export_file_sha = sha_file(out["export"])
    vig_sha = sha_file(vig)
    run = [("run_utc", t0.isoformat(timespec="seconds")), ("source", "deposited vignettes.csv.gz"),
           ("input_deposit_vignettes_sha256", vig_sha)]
    provenance(derived / "metadata_clean.provenance.csv", run + [
        ("input_export", out["export"].name), ("input_export_sha256", export_file_sha),
        ("output_clean", out["clean"].name), ("output_clean_sha256", sha["clean"]),
        ("n_clean", n["rows"]), ("n_validated", n["validated"]), ("n_human_positive", n["positive"]),
        ("n_model_positive", n["model_positive"]), ("n_model_classified", n["classified"])])
    provenance(derived / "metadata_wind.provenance.csv", run + [
        ("input_clean", out["clean"].name), ("input_clean_sha256", sha["clean"]),
        ("output_wind", out["wind"].name), ("output_wind_sha256", sha["wind"]),
        ("n_clean", n["rows"]), ("n_with_ecmwf", n["with_ecmwf"]),
        ("n_with_ecmwf_and_nrcs", n["with_ecmwf_and_nrcs"])])
    provenance(derived / "metadata_rain.provenance.csv", run + [
        ("input_clean", out["clean"].name), ("input_clean_sha256", sha["clean"]),
        ("input_rain_months", f"{first_m[:4]}-{first_m[4:]}:{last_m[:4]}-{last_m[4:]}"),
        ("input_rain_n_months", len(months)),
        ("output_rain", out["rain"].name), ("output_rain_sha256", sha["rain"]),
        ("n_clean", n["rows"]), ("n_in_pulled_months", n["pulled"]), ("n_matched", n["pulled"])])

    print(f"[vignettes] {n['rows']:,} rows in {t_rows:.0f}s; {n['validated']:,} reviewed, "
          f"{n['positive']:,} confirmed positives, {n['classified']:,} scored, model {next(iter(versions))}")
    print(f"[wind] {n['with_ecmwf']:,} with an ECMWF speed, {n['with_ecmwf_and_nrcs']:,} also with an NRCS")
    print(f"[rain] {n['pulled']:,} vignettes in {len(months)} IMERG months, {first_m} to {last_m}")
    print(f"[panel] {n['panel']:,} vignettes flagged in_seasonal_panel in the deposit")
    print(f"[literature] {n_regions} study regions, {n_papers} papers")
    for k, p in out.items():
        print(f"[wrote] {p.relative_to(target)}  {p.stat().st_size:,} bytes  content sha256 {sha[k][:16]}")
    print(f"=== done, {time.time() - tick:.0f}s, peak {peak_gb():.2f} GB ===")


def check_panel(deposit, run):
    """Panel membership from build_panel.py against the deposit's flag, row for row."""
    tick = time.time()
    panel = pd.read_csv(Path(run) / "panel" / "analysis_panel.csv.gz", usecols=["esa_id"], dtype=str)["esa_id"]
    if panel.duplicated().any():
        refuse("the panel repeats an esa_id")
    v = pd.read_csv(deposit / "vignettes.csv.gz", usecols=["esa_id", "in_seasonal_panel"], dtype=str)
    rebuilt = v["esa_id"].isin(set(panel))
    flag = v["in_seasonal_panel"] == "True"
    stray = len(set(panel) - set(v["esa_id"]))
    only_rebuilt, only_flag = int((rebuilt & ~flag).sum()), int((~rebuilt & flag).sum())
    print(f"[panel check] rebuilt {len(panel):,}, deposit flag {int(flag.sum()):,}; in the rebuilt panel only "
          f"{only_rebuilt:,}, flagged only {only_flag:,}, not in the deposit {stray:,}; "
          f"disagreements {only_rebuilt + only_flag + stray:,} ({time.time() - tick:.0f}s)")
    return only_rebuilt + only_flag + stray


# ---------------------------------------------------------------- selftest

def selftest():
    import tempfile
    fails = []

    def check(name, got, want):
        ok = got == want
        print(f"  {name}: {'PASS' if ok else 'FAIL'}" + ("" if ok else f" (got {got!r}, want {want!r})"))
        if not ok:
            fails.append(name)

    ids = ["s1a-wv1-slc-vv-20190105t001122-20190105t001125-025321-02cd4b-010",
           "s1b-wv2-slc-vv-20190228t235959-20190228t240002-020000-0aaaaa-002",
           "s1c-wv1-slc-vv-20250331t232104-20250331t232107-001691-002d78-001"]
    v = pd.DataFrame({
        "esa_id": ids,
        "acquisition_time_utc": ["2019-01-05T00:11:22Z", "2019-02-28T23:59:59Z", "2025-03-31T23:21:04Z"],
        "latitude": ["-26.678316", "0.1", "45.0"], "longitude": ["-73.3337335", "180.0", "-0.5"],
        "subswath": ["WV1", "WV2", "WV1"], "pass_direction": ["ascending"] * 3,
        "incidence_angle": ["23.6", "", "36.5"], "model_version": ["m1", "m1", ""],
        "model_score": ["0.97", "1.0697019e-05", ""], "model_label": ["positive", "negative", ""],
        "expert_verdict": ["positive", "not reviewed", "invalid"],
        "ecmwf_wind_speed_10m": ["5.5", "", "7.0"], "ecmwf_wind_direction_10m": ["186.9", "", "10.0"],
        "sar_wind_speed_10m": ["5.1", "", ""], "nrcs_db": ["-6.3", "", "-23.0"], "ipf_version": ["003.31", "", "002.91"],
        "imerg_rain_class": ["no rain", "rain", ""], "imerg_rain_mean": ["0.0", "1.25", ""],
        "imerg_rain_max": ["0.0", "3.0", ""], "imerg_rain_center": ["0.0", "0.5", ""],
        "imerg_cells_valid": ["9.0", "12.0", ""], "imerg_cells": ["9.0", "12.0", ""],
        "in_seasonal_panel": ["True", "False", "False"]})
    cl = clean_part(v)
    check("clean columns", list(cl.columns), CLEAN_COLS)
    check("time as the export wrote it", list(cl["datetime"]),
          ["2019-01-05 00:11:22+00:00", "2019-02-28 23:59:59+00:00", "2025-03-31 23:21:04+00:00"])
    check("verdicts back to the export's", list(cl["human_verdict"]), ["verified_positive", "", "invalid"])
    check("reviewed", list(cl["human_validated"]), ["True", "False", "True"])
    check("confirmed", list(cl["human_positive"]), ["True", "False", "False"])
    check("unscored is classified False and model_positive False",
          (list(cl["model_classified"]), list(cl["model_positive"])), (["True", "True", "False"], ["True", "False", "False"]))
    check("score kept as text", list(cl["model_confidence"]), ["0.97", "1.0697019e-05", ""])
    wi = wind_part(v, cl)
    check("wind columns", list(wi.columns), WIND_COLS)
    check("Level-2 fields by name", (list(wi["oswNrcs"]), list(wi["ipf"]), list(wi["oswEcmwfWindDirection"])),
          (["-6.3", "", "-23.0"], ["003.31", "", "002.91"], ["186.9", "", "10.0"]))
    ra = rain_part(v)
    check("rain columns", list(ra.columns), RAIN_COLS)
    check("pulled where the fields are", list(ra["rain_month_pulled"]), ["True", "True", "False"])
    bad = v.copy()
    bad.loc[0, "imerg_rain_max"] = ""
    try:
        rain_part(bad)
        check("refuses a half-filled rain row", "accepted", "refused")
    except Refused:
        check("refuses a half-filled rain row", "refused", "refused")
    bad = v.copy()
    bad.loc[1, "acquisition_time_utc"] = "2019-02-28T23:59:58Z"
    try:
        clean_part(bad)
        check("refuses a time that is not esa_id's", "accepted", "refused")
    except Refused:
        check("refuses a time that is not esa_id's", "refused", "refused")

    # The written files read back as the stages read them: the bool columns as bool, a float as the same
    # double, the text columns as text.
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "dep").mkdir()
        with gzip.open(tmp / "dep" / "vignettes.csv.gz", "wt", encoding="utf-8", newline="") as fh:
            v.to_csv(fh, index=False, lineterminator="\n")
        pd.DataFrame({"paper_id": ["11", "14"], "authors": ["A", "B"], "year_published": ["1980", "2003"],
                      "title": ["t1", "t2"], "journal": ["j", "j"], "doi": ["10.1/x", ""],
                      "study_region": ["r1", "r2"], "ocean_basin": ["Indian Ocean", "North Pacific Ocean"],
                      "lat_min": ["4.0", "44.6"], "lat_max": ["17.0", "45.4"], "lon_min": ["91.0", "-124.5"],
                      "lon_max": ["100.0", "-124.0"], "site_lat": ["6.883", ""], "site_lon": ["97.067", ""]}
                     ).to_csv(tmp / "dep" / "literature_study_regions.csv", index=False)
        load(tmp / "dep", tmp / "repo")
        back = pd.read_csv(tmp / "repo" / "data" / "derived" / "metadata_wind.csv.gz", dtype={"esa_id": str, "ipf": str})
        check("bools read as bool", [str(back[c].dtype) for c in ("human_validated", "human_positive", "model_positive")],
              ["bool"] * 3)
        check("ipf read as text", list(back["ipf"].fillna("")), ["003.31", "", "002.91"])
        check("score read as the same double", float(back["model_confidence"][1]), float("1.0697019e-05"))
        prov = pd.read_csv(tmp / "repo" / "data" / "derived" / "metadata_wind.provenance.csv").set_index("metric")["value"]
        check("wind provenance names its output", prov["output_wind_sha256"],
              sha_content(tmp / "repo" / "data" / "derived" / "metadata_wind.csv.gz"))
        rp = pd.read_csv(tmp / "repo" / "data" / "derived" / "metadata_rain.provenance.csv").set_index("metric")["value"]
        check("rain months from the filled rows", rp["input_rain_months"], "2019-01:2019-02")
        import openpyxl
        ws = openpyxl.load_workbook(tmp / "repo" / "data" / "ISW_literature_spatial_coverage.xlsx")[SHEET]
        row = [c.value for c in ws[3]]
        check("literature by position", (row[0], row[2], row[6], row[7:11], row[16]),
              (11, 1980, "Indian Ocean", [4.0, 17.0, 91.0, 100.0], "10.1/x"))
        check("left-out columns empty", (row[13], row[15], row[17]), (None, None, None))
        load(tmp / "dep", tmp / "repo")
        check("a second load over its own files", (tmp / "repo" / "data" / "derived" / STAMP).exists(), True)
        (tmp / "work" / "data" / "derived").mkdir(parents=True)
        (tmp / "work" / "data" / "derived" / "metadata_clean.csv.gz").write_bytes(b"")
        try:
            load(tmp / "dep", tmp / "work")
            check("refuses a folder of files it did not write", "accepted", "refused")
        except Refused:
            check("refuses a folder of files it did not write", "refused", "refused")
        (tmp / "work2" / "data").mkdir(parents=True)
        (tmp / "work2" / "data" / "MANIFEST.tsv").write_text("")
        try:
            load(tmp / "dep", tmp / "work2")
            check("refuses a working copy", "accepted", "refused")
        except Refused:
            check("refuses a working copy", "refused", "refused")

    print(f"=== {'all passed' if not fails else str(len(fails)) + ' failed: ' + ', '.join(fails)} ===")
    return not fails


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--deposit", type=Path, help="folder holding vignettes.csv.gz and literature_study_regions.csv")
    ap.add_argument("--target", type=Path, default=ROOT, help="repository to write data/ into (default: this one)")
    ap.add_argument("--check-panel", type=Path, metavar="RUN", help="compare RUN's panel with in_seasonal_panel")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.deposit is None:
        sys.exit("refusing: --deposit is required")
    if a.check_panel:
        sys.exit(1 if check_panel(a.deposit, a.check_panel) else 0)
    load(a.deposit, a.target.resolve())


if __name__ == "__main__":
    main()
