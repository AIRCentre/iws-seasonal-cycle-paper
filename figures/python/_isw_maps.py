#!/usr/bin/env python3
"""
Shared map helpers for the ISW figures.

Imported by the plot_*.py scripts in this folder.

One house style: Robinson projection, white background, light
ocean, sans-serif. The footprint and H3 geometry, the antimeridian handling and
the ocean-coverage denominator are defined here once, so every figure uses the
same definition.

Inputs resolve to the canonical date-free files in data/ unless a path is passed.
Each figure emits a <stem>.stats.csv sidecar carrying its inputs, their SHA-256s
and the numbers it computed. The Julia values script reads that sidecar, so a
coverage percentage is computed once, here, and Julia takes it as written.
"""

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter, NullFormatter
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import numpy as np
import pandas as pd
import re
from shapely.ops import unary_union
from cartopy.io.shapereader import natural_earth, Reader
from cartopy.mpl.ticker import LongitudeFormatter


# figures/python/ -> repo root
REPO_ROOT = Path(__file__).resolve().parents[2]

# Canonical date-free inputs at fixed paths.
CANONICAL_EXPORT = REPO_ROOT / "data" / "metadata_validated.csv.gz"
CANONICAL_LITERATURE = REPO_ROOT / "data" / "ISW_literature_spatial_coverage.xlsx"
CANONICAL_CLEAN = REPO_ROOT / "data" / "derived" / "metadata_clean.csv.gz"
LITERATURE_SHEET = "ISW Literature Coverage"

OUTPUT_LOG = REPO_ROOT / "figures" / "output_log.tsv"
FIGURE_OUTPUT_DIR = REPO_ROOT / "figures" / "python"         # figure PNGs and .stats.csv sidecars; build_paper_values.jl reads the sidecars from here

EARTH_R_KM = 6371.0088
OCEAN_KM2 = 361_900_000.0       # accepted global ocean area, coverage denominator
# The projection seam (map edge) sits opposite CENTRAL_LONGITUDE. At 150 E it was 30 W,
# straight down the Atlantic, crossing 16,031 km of the WV envelope. Moved to 19 E through
# southern Africa: of the meridians within 5 deg of Cape Agulhas
# (20.0 E) it crosses the least of the WV envelope, 3,988 km, all of it south of the Cape.
# Written as -161 rather than 199 so
# it stays in [-180, 180]. Everything that depends on the edge reads SEAM_LONGITUDE.
CENTRAL_LONGITUDE = -161
SEAM_LONGITUDE = (CENTRAL_LONGITUDE + 360) % 360 - 180

# Natural Earth resolution for the land/ocean definition. One constant
# drives all four uses: the on-land drop mask, the H3 ocean cells, the envelope's
# land clip and the drawn coastline. A figure that clips study boxes
# against a coast it does not draw cuts them along an invisible line. 50m rather
# than 10m: at 180 mm the whole world is 180 mm wide, so 50m already resolves
# finer than the page prints, and 10m multiplies the vertex count enough to slow
# containment over millions of centroids for no visible gain.
COASTLINE_RES = "50m"

STYLE = {
    "ocean_colour":      "#d6eaf8",
    "land_colour":       "#e8e8e8",
    "coastline_colour":  "#888888",
    "coastline_width":   1.0,
    "gridline_colour":   "#999999",
    "gridline_alpha":    0.55,
    "lit_box_facecolour": "#CC79A7",
    "lit_box_edgecolour": "#8f5575",
    "lit_box_alpha":      0.40,
    "lit_box_linewidth":  1.0,
    "envelope_edgecolour": "#009E73",          # WV coverage envelope outline (Okabe-Ito bluish green)
    "envelope_facecolour": "#009E73",
    # Raised from 0.15: at 0.15 over the #d6eaf8 ocean the envelope blended
    # to about #b6dee4, barely separable from unobserved ocean. A style key rather than a
    # literal because the map fill and the legend swatch must not drift apart.
    "envelope_facealpha": 0.24,
    "envelope_linewidth":  1.0,
    "footprint_colour":   "#8fb1d6",            # light blue, reads under red
    "footprint_validated_colour": "#D55E00",    # confirmed positives (Okabe-Ito vermillion), on top
    "density_cmap":       "viridis",
    "title_colour":       "#1a1a1a",
    "panel_label_colour": "#000000",
    "background_colour":  "#ffffff",
}


# ---------------------------------------------------------------------------
# Input resolution, hashing, provenance
# ---------------------------------------------------------------------------

def resolve_export(arg):
    p = Path(arg) if arg else CANONICAL_EXPORT
    if not p.is_file():
        sys.exit(f"export not found: {p}\n"
                 f"expected the canonical {CANONICAL_EXPORT.name} in data/, "
                 f"or pass --export explicitly.")
    return p


def resolve_literature(arg):
    p = Path(arg) if arg else CANONICAL_LITERATURE
    if not p.is_file():
        sys.exit(f"literature workbook not found: {p}\n"
                 f"expected the canonical {CANONICAL_LITERATURE.name} in data/, "
                 f"or pass --literature explicitly.")
    return p


def resolve_clean(arg):
    p = Path(arg) if arg else CANONICAL_CLEAN
    if not p.is_file():
        sys.exit(f"cleaned table not found: {p}\n"
                 f"run reproduce.sh, which writes it, "
                 f"or pass --clean explicitly.")
    return p


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_of_gz_content(path):
    """SHA-256 of the *decompressed* bytes of a gzip file. The clean archive's
    gzip container carries a write-time mtime and is not byte-reproducible, so
    the audit chain hashes the decompressed content. Equals
    `gunzip -c <f> | sha256` and the Julia gate's `gzip -dc | shasum -a 256`."""
    import gzip
    h = hashlib.sha256()
    with gzip.open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def use_sans_serif():
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Helvetica", "Arial", "DejaVu Sans"]
    # matplotlib's default (fonttype 3) writes each glyph as a drawing program rather
    # than an outline font, which production rejects and which leaves the PDF with no
    # ToUnicode map, so figure text is neither selectable nor searchable. 42 = TrueType.
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42


def ensure_natural_earth():
    """Make sure the shapefiles at COASTLINE_RES are cached. natural_earth() returns
    the cached path when present and only downloads when missing, so this is a no-op
    on every run after the first."""
    for category, name in (("physical", "ocean"), ("physical", "land"),
                           ("physical", "coastline"),
                           ("cultural", "admin_0_boundary_lines_land")):
        try:
            natural_earth(resolution=COASTLINE_RES, category=category, name=name)
        except Exception as e:
            sys.exit(f"could not obtain Natural Earth {category}/{name} "
                     f"at {COASTLINE_RES}: {e}\n"
                     f"check connectivity and re-run.")


def run_stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def stamp_and_log(fig, out_path, dpi, script, **savefig_kw):
    """Save the PNG and a companion vector PDF, and append a render-index row to
    figures/output_log.tsv (timestamp, output, script, command) for each. The
    figure files carry no provenance of their own: a figure goes out to readers,
    so its record stays in the log. out_path is the PNG path; the PDF is written alongside it
    with the same stem. The PDF is the vector deliverable and the PNG is for
    quick viewing. The footprint collections are rasterised, so they
    embed as a single raster and the PDF stays small; everything else stays vector."""
    when = datetime.now(timezone.utc).isoformat()
    # Paths under the repository are logged relative to it.
    command = " ".join(sys.argv).replace(str(REPO_ROOT) + "/", "")
    out_path = Path(out_path)
    pdf_path = out_path.with_suffix(".pdf")
    fig.savefig(out_path, dpi=dpi,
                metadata={"Software": None}, **savefig_kw)
    # The PDF backend takes PDF info keys; None drops matplotlib's defaults.
    fig.savefig(pdf_path, dpi=dpi,
                metadata={"Title": out_path.stem, "Creator": None, "Producer": None,
                          "CreationDate": None},
                **savefig_kw)
    write_header = not OUTPUT_LOG.exists()
    with OUTPUT_LOG.open("a") as fh:
        if write_header:
            fh.write("timestamp\toutput\tscript\tcommand\n")
        for name in (out_path.name, pdf_path.name):
            fh.write(f"{when}\t{name}\t{script}\t{command}\n")


def write_sidecar(sidecar_path, stats):
    """Write the current figure's numbers to a fixed-name <prefix>.stats.csv. The
    name is stable: the Julia values script reads it without resolving
    a latest-by-stamp file. Per-render history lives in output_log.tsv, so the sidecar can be the current snapshot."""
    side = Path(sidecar_path)
    with side.open("w") as fh:
        fh.write("metric,value\n")
        for k, v in stats.items():
            fh.write(f"{k},{v}\n")
    print(f"  sidecar -> {side.name}")
    return side


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_literature_data(xlsx_path, sheet_name=LITERATURE_SHEET):
    """Literature bounding boxes from the workbook (row 1 group headers, row 2
    column headers, data from row 3). Rows without a full bbox are skipped."""
    import openpyxl
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    ws = wb[sheet_name]
    records = []
    for row in ws.iter_rows(min_row=3, values_only=True):
        pid = row[0]
        if pid is None:
            break
        lat_min, lat_max = row[7], row[8]
        lon_min, lon_max = row[9], row[10]
        if any(v is None for v in (lat_min, lat_max, lon_min, lon_max)):
            continue
        records.append({
            "paper_id": pid, "authors": row[1], "year": row[2],
            "region": row[5], "basin": row[6],
            "lat_min": float(lat_min), "lat_max": float(lat_max),
            "lon_min": float(lon_min), "lon_max": float(lon_max),
            "site_lat": float(row[11]) if row[11] is not None else None,
            "site_lon": float(row[12]) if row[12] is not None else None,
        })
    wb.close()
    df = pd.DataFrame(records)
    # The workbook's year is occasionally non-numeric. Coerce it, and name every
    # row that does not parse so the workbook can be corrected.
    raw_year = df["year"]
    df["year"] = pd.to_numeric(raw_year, errors="coerce")
    bad = df["year"].isna()
    if bad.any():
        for pid, yr in zip(df.loc[bad, "paper_id"], raw_year[bad]):
            print(f"[literature] WARNING non-numeric year for paper {pid!r}: "
                  f"{yr!r}, excluded from the year range; fix it in the workbook")
    print(f"[literature] {len(df)} records with bounding boxes "
          f"({int(bad.sum())} with an unparseable year).")
    return df


_ESA_TS = re.compile(r"-(\d{8}t\d{6})-")


def _parse_times(df):
    """Acquisition time of each vignette, from the imagette start stamp in esa_id.

    start_time_utc is only the fallback for an esa_id that does not parse, because it is
    not the vignette's time on every row: the March-April 2026 backfill (collection
    sentinel-1-slc-wv) wrote the product's start onto every vignette of a datatake, up to
    36 min early. The disagreement is counted on each
    run. A start_time_utc later than the esa_id time stops the run: a product start can
    only be earlier, so a later one means the column holds something not understood."""
    t = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")
    if "esa_id" in df.columns:
        ts = df["esa_id"].astype(str).str.extract(_ESA_TS, expand=False)
        t = pd.to_datetime(ts, format="%Y%m%dt%H%M%S", utc=True, errors="coerce")
    n_esa, n_fallback = int(t.notna().sum()), 0
    if "start_time_utc" in df.columns:
        try:
            st = pd.to_datetime(df["start_time_utc"], format="ISO8601", utc=True, errors="coerce")
        except (ValueError, TypeError):
            st = pd.to_datetime(df["start_time_utc"], utc=True, errors="coerce")
        both = t.notna() & st.notna()
        diff = (st[both] - t[both]).dt.total_seconds()
        n_late = int((diff >= 1).sum())
        if n_late:
            sys.exit(f"refusing: start_time_utc is later than the esa_id time on {n_late:,} rows, "
                     f"which a product start cannot be.")
        print(f"[time] start_time_utc earlier than esa_id by 1 s or more on "
              f"{int((diff <= -1).sum()):,} rows (product start); esa_id used")
        fill = t.isna() & st.notna()
        n_fallback = int(fill.sum())
        t = t.where(~fill, st)
    print(f"[time] {n_esa:,} times from esa_id, {n_fallback:,} from start_time_utc")
    return t


def _coerce_flag(series):
    """Postgres CSV \\copy writes booleans as 't'/'f'; accept those plus the usual
    spellings, anything else reads false."""
    if series.dtype == bool:
        return series.to_numpy()
    return (series.astype(str).str.strip().str.lower()
            .isin(["t", "true", "1", "yes"]).to_numpy())


def load_archive_metadata(path, keep_raw=False):
    """Per-vignette centroids from the E6 bounding boxes (antimeridian-safe),
    plus the validation flags. Only the needed columns are read, so the bulky
    EWKT geom column never reaches memory."""
    header = pd.read_csv(path, nrows=0).columns
    needed = ["bbox_min_lon_e6", "bbox_min_lat_e6", "bbox_max_lon_e6", "bbox_max_lat_e6"]
    missing = [c for c in needed if c not in header]
    if missing:
        raise ValueError(f"archive CSV missing required columns: {missing}")
    wanted = list(needed)
    for opt in ("start_time_utc", "esa_id", "human_validated", "human_positive",
                "human_verdict", "model_positive", "model_confidence"):
        if opt in header:
            wanted.append(opt)
    # Text and flag columns are read as text. With the archive from 2017, whole read chunks of
    # 2019-20 hold no model verdict; inferred per chunk, such a column came out float in some
    # chunks and text in others, and pandas 3.0.1 crashed on it. An empty cell stays
    # missing, so model_classified below still means the classifier reached the vignette.
    text = ("start_time_utc", "esa_id", "human_validated", "human_positive", "human_verdict", "model_positive")
    df = pd.read_csv(path, usecols=wanted, dtype={c: str for c in text if c in wanted})

    lo = df["bbox_min_lon_e6"].to_numpy(dtype="float64") / 1e6
    hi = df["bbox_max_lon_e6"].to_numpy(dtype="float64") / 1e6
    lat = (df["bbox_min_lat_e6"].to_numpy(dtype="float64")
           + df["bbox_max_lat_e6"].to_numpy(dtype="float64")) / 2.0 / 1e6
    wrap = lo > hi
    n_wrap = int(wrap.sum())
    hi_adj = np.where(wrap, hi + 360.0, hi)
    lon = (lo + hi_adj) / 2.0
    lon = (lon + 180.0) % 360.0 - 180.0

    out = pd.DataFrame({"lat": lat, "lon": lon})
    out["datetime"] = (_parse_times(df) if {"esa_id", "start_time_utc"} & set(df.columns)
                       else pd.NaT)
    for flag in ("human_validated", "human_positive"):
        out[flag] = _coerce_flag(df[flag]) if flag in df.columns else False
    # The model's verdict has three states: NULL means the classifier has not
    # reached this vignette, false means it ran and saw nothing. _coerce_flag collapses
    # both to False, which is right for the numerator and wrong for the denominator,
    # because the tier-1 rate is positives per classified vignette. So classified is
    # taken from the raw column before coercion, and there is no fallback to True: an
    # export without the column yields an all-False mask and a tier-1 count of zero,
    # which is visible.
    if "model_positive" in df.columns:
        out["model_positive"] = _coerce_flag(df["model_positive"])
        out["model_classified"] = df["model_positive"].notna().to_numpy()
    else:
        out["model_positive"] = False
        out["model_classified"] = False
    if "model_confidence" in df.columns:
        out["model_confidence"] = df["model_confidence"].to_numpy(dtype="float64")
    # The reviewer's verdict, as one of the four enum values or empty where unreviewed.
    # Kept as text rather than reduced to flags: human_conclusive is the useful derived
    # mask (positive or negative, i.e. the reviewer could tell), and it is the denominator
    # the adjudication protocol uses. Absent from older exports, where it becomes
    # empty and human_conclusive falls back to human_validated so nothing silently
    # changes denominator on a stale input.
    if "human_verdict" in df.columns:
        out["human_verdict"] = df["human_verdict"].fillna("").astype(str).to_numpy()
        out["human_conclusive"] = np.isin(out["human_verdict"],
                                          ["verified_positive", "verified_negative"])
    else:
        out["human_verdict"] = ""
        out["human_conclusive"] = out["human_validated"]
    if keep_raw:
        if "esa_id" in df.columns:
            out["esa_id"] = df["esa_id"].to_numpy()
        for _c in ("bbox_min_lon_e6", "bbox_min_lat_e6", "bbox_max_lon_e6", "bbox_max_lat_e6"):
            out[_c] = df[_c].to_numpy()

    print(f"[archive] {len(out):,} vignettes; "
          f"{int(out['human_validated'].sum()):,} validated, "
          f"{int(out['human_positive'].sum()):,} confirmed positive.")
    if out["model_classified"].any():
        print(f"[archive] model tier: {int(out['model_classified'].sum()):,} classified, "
              f"{int(out['model_positive'].sum()):,} model-positive "
              f"({100 * out['model_positive'].sum() / out['model_classified'].sum():.2f}% "
              f"of classified).")
    else:
        print("[archive] model tier: no model_positive column in this export.")
    if n_wrap:
        print(f"[archive] antimeridian-corrected centroids: {n_wrap:,} "
              f"({100 * n_wrap / len(out):.2f}%).")
    n_badtime = int(out["datetime"].isna().sum())
    if n_badtime:
        print(f"[archive] unparseable acquisition times: {n_badtime:,} "
              f"({100 * n_badtime / len(out):.2f}%).")
    return out


def load_clean_archive(path):
    """Read the cleaned centroid table: ocean-only centroids with the validation
    flags, antimeridian already resolved. The figures read this table, never the
    raw export."""
    df = pd.read_csv(path)
    out = pd.DataFrame({"lat": df["lat"].to_numpy(dtype="float64"),
                        "lon": df["lon"].to_numpy(dtype="float64")})
    if "datetime" in df.columns:
        # format="ISO8601" for the same reason _parse_times needs it: the export
        # mixes timestamp precision, and letting pandas infer one format from the
        # first row silently coerces every row that does not match to NaT, which
        # drops ~5% of the archive out of any year filter.
        out["datetime"] = pd.to_datetime(df["datetime"], format="ISO8601",
                                         utc=True, errors="coerce")
    else:
        out["datetime"] = pd.NaT
    n_nat = int(out["datetime"].isna().sum())
    if n_nat:
        print(f"[clean] WARNING {n_nat:,} unparseable timestamps "
              f"({100 * n_nat / len(out):.2f}%); these drop out of any date filter")
    for flag in ("human_validated", "human_positive"):
        out[flag] = _coerce_flag(df[flag]) if flag in df.columns else False
    # Same three-state handling as load_archive_metadata; see the note there.
    if "model_positive" in df.columns:
        out["model_positive"] = _coerce_flag(df["model_positive"])
        out["model_classified"] = df["model_positive"].notna().to_numpy()
    else:
        out["model_positive"] = False
        out["model_classified"] = False
    if "model_confidence" in df.columns:
        out["model_confidence"] = df["model_confidence"].to_numpy(dtype="float64")
    # Same verdict handling as load_archive_metadata; see the note there.
    if "human_verdict" in df.columns:
        out["human_verdict"] = df["human_verdict"].fillna("").astype(str).to_numpy()
        out["human_conclusive"] = np.isin(out["human_verdict"],
                                          ["verified_positive", "verified_negative"])
    else:
        out["human_verdict"] = ""
        out["human_conclusive"] = out["human_validated"]
    print(f"[clean] {len(out):,} ocean vignettes; "
          f"{int(out['human_validated'].sum()):,} validated, "
          f"{int(out['human_positive'].sum()):,} confirmed positive.")
    if (out["human_verdict"] != "").any():
        n_con = int(out["human_conclusive"].sum())
        n_val = int(out["human_validated"].sum())
        print(f"[clean] verdicts: {n_con:,} conclusive of {n_val:,} reviewed "
              f"({n_val - n_con:,} inconclusive or invalid); positives per reviewed "
              f"{100 * out['human_positive'].sum() / max(n_val, 1):.2f}%, "
              f"per conclusive {100 * out['human_positive'].sum() / max(n_con, 1):.2f}%")
    else:
        print("[clean] verdicts: no human_verdict column; conclusive falls back to reviewed.")
    if out["model_classified"].any():
        print(f"[clean] model tier: {int(out['model_classified'].sum()):,} classified, "
              f"{int(out['model_positive'].sum()):,} model-positive "
              f"({100 * out['model_positive'].sum() / out['model_classified'].sum():.2f}% "
              f"of classified).")
    else:
        print("[clean] model tier: no model_positive column in this clean table.")
    return out


# Land geometry and ocean H3 denominator, built once per run.
_LAND = None
_H3_OCEAN = {}


def _get_land_geometry():
    global _LAND
    if _LAND is None:
        shp = natural_earth(resolution=COASTLINE_RES, category="physical", name="land")
        _LAND = unary_union([rec.geometry for rec in Reader(shp).records()])
    return _LAND


def ocean_on_land_mask(df):
    """Boolean mask of centroids that fall on land, the project's one definition
    of 'on land'. WV mode is open ocean, so an on-land centroid is a
    coastline artefact or a corrupted coordinate. Vectorised containment."""
    land = _get_land_geometry()
    x, y = df["lon"].to_numpy(), df["lat"].to_numpy()
    t0 = time.perf_counter()
    try:
        from shapely import contains_xy
        on_land = contains_xy(land, x, y)
    except Exception:
        from shapely.vectorized import contains
        on_land = contains(land, x, y)
    print(f"[ocean] containment over {len(df):,} points in "
          f"{time.perf_counter() - t0:.2f}s; {int(on_land.sum()):,} on land.")
    return on_land


def filter_ocean_only(df):
    """Drop centroids on land. Thin wrapper over ocean_on_land_mask, kept for any
    caller that wants the filtered frame directly."""
    on_land = ocean_on_land_mask(df)
    n_before = len(df)
    df = df[~on_land].reset_index(drop=True)
    print(f"[filter] removed {n_before - len(df):,} on-land points; "
          f"{len(df):,} remain.")
    return df


def _h3_ocean_cells(res, sample_deg):
    """H3 cells at `res` whose centre is in ocean (the coverage denominator).
    Cached per (res, sample_deg) for the run."""
    import h3
    key = (res, sample_deg)
    if _H3_OCEAN.get("key") == key:
        return _H3_OCEAN["cells"]
    shp = natural_earth(resolution=COASTLINE_RES, category="physical", name="ocean")
    ocean = unary_union([rec.geometry for rec in Reader(shp).records()])
    lons = np.arange(-180.0, 180.0, sample_deg)
    lats = np.arange(-85.0, 85.0, sample_deg)
    LON, LAT = np.meshgrid(lons, lats)
    x, y = LON.ravel(), LAT.ravel()
    try:
        from shapely import contains_xy
        inocean = contains_xy(ocean, x, y)
    except Exception:
        from shapely.vectorized import contains
        inocean = contains(ocean, x, y)
    cells = {h3.latlng_to_cell(float(a), float(o), res)
             for a, o in zip(y[inocean], x[inocean])}
    _H3_OCEAN.update(key=key, cells=cells)
    return cells


def h3_count_cells(lat, lon, res):
    """Bin points to H3 cells at `res`, returning {cell: count}. The density
    panels and the reach producer both bin through this function."""
    import h3
    counts = {}
    for c in (h3.latlng_to_cell(float(a), float(o), res) for a, o in zip(lat, lon)):
        counts[c] = counts.get(c, 0) + 1
    return counts


def h3_reach_stats(occupied_cells, res, ocean_cells):
    """Observational reach: how many ocean cells at `res` are touched. Pure
    arithmetic over a set of occupied cells and the ocean denominator, so the
    figures and the values producer compute reach identically."""
    occupied = set(occupied_cells)
    ocean = set(ocean_cells)
    denom = len(ocean)
    touched = len(occupied & ocean)
    pct = 100.0 * touched / denom if denom else float("nan")
    return {"h3_res": res, "ocean_cells_total": denom,
            "ocean_cells_touched": touched, "reach_pct": pct}


# ---------------------------------------------------------------------------
# Open-ocean reach denominator (World Seas IHO v3, marginal/enclosed seas removed)
# ---------------------------------------------------------------------------

WORLD_SEAS_SHP = REPO_ROOT / "data" / "external" / "World_Seas_IHO_v3" / "World_Seas_IHO_v3.shp"
WV_ENVELOPE_GEOJSON = REPO_ROOT / "data" / "derived" / "wv_envelope_full_r2.geojson"
OPEN_OCEAN_EXCLUDE = REPO_ROOT / "data" / "external" / "open_ocean_exclude.txt"
_OPEN_OCEAN = {}
_WV_ENVELOPE = {}


def load_open_ocean_exclude(path=None):
    """The marginal/enclosed-sea NAMEs excluded from the open-ocean denominator.
    One name per line; blanks and #-comments ignored."""
    p = Path(path) if path else OPEN_OCEAN_EXCLUDE
    names = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines()]
    return [n for n in names if n and not n.startswith("#")]


def open_ocean_geometry(exclude_names, world_seas_shp=None):
    """Union of the World Seas IHO v3 polygons whose NAME is not in exclude_names.
    Exits if an excluded name matches no polygon, so a typo in the list cannot keep
    a sea in."""
    shp = Path(world_seas_shp) if world_seas_shp else WORLD_SEAS_SHP
    if not shp.is_file():
        sys.exit(f"World Seas shapefile not found: {shp}\n"
                 f"unzip data/external/World_Seas_IHO_v3.zip (see README.md, Data).")
    exclude = set(exclude_names)
    kept, kept_names, dropped_names, seen = [], [], [], set()
    for rec in Reader(str(shp)).records():
        name = rec.attributes.get("NAME")
        seen.add(name)
        if name in exclude:
            dropped_names.append(name)
        else:
            kept.append(rec.geometry); kept_names.append(name)
    missing = exclude - seen
    if missing:
        sys.exit(f"open-ocean exclude list has name(s) not in World Seas: {sorted(missing)}")
    return unary_union(kept), kept_names, dropped_names


def open_ocean_cells(res, sample_deg, exclude_names, world_seas_shp=None):
    """H3 cells at res whose centre lies in open ocean (the reach denominator). Same
    grid-containment construction as _h3_ocean_cells, over World Seas minus the
    marginal/enclosed seas. Cached per (res, sample_deg, exclude set)."""
    import h3
    key = (res, sample_deg, frozenset(exclude_names))
    if _OPEN_OCEAN.get("key") == key:
        return _OPEN_OCEAN["cells"]
    geom, kept_names, dropped_names = open_ocean_geometry(exclude_names, world_seas_shp)
    lons = np.arange(-180.0, 180.0, sample_deg)
    lats = np.arange(-85.0, 85.0, sample_deg)
    LON, LAT = np.meshgrid(lons, lats)
    x, y = LON.ravel(), LAT.ravel()
    t0 = time.perf_counter()
    try:
        from shapely import contains_xy
        inside = contains_xy(geom, x, y)
    except Exception:
        from shapely.vectorized import contains
        inside = contains(geom, x, y)
    cells = {h3.latlng_to_cell(float(a), float(o), res)
             for a, o in zip(y[inside], x[inside])}
    print(f"  [open-ocean r{res}] {len(kept_names)} kept / {len(dropped_names)} excluded "
          f"polygons; {int(inside.sum()):,} ocean grid points -> {len(cells):,} cells "
          f"in {time.perf_counter() - t0:.1f}s")
    _OPEN_OCEAN.update(key=key, cells=cells)
    return cells


def load_wv_envelope(path=None):
    """The empirical WV coverage envelope as a shapely geometry, cached for the run.

    Built by analysis/wv_scope/build_envelope.py from the H3 cells the vignette
    footprints occupy over the whole archive, dissolved and clipped to land. It is
    a neighbourhood envelope at the r2 grain, by the same moving-feature logic that
    sets r2 for reach. Figures clip the literature boxes against it so the prior
    record is shown over the ocean wave mode observes."""
    from shapely.geometry import shape
    p = Path(path) if path else WV_ENVELOPE_GEOJSON
    key = str(p)
    if _WV_ENVELOPE.get("key") == key:
        return _WV_ENVELOPE["geom"]
    if not p.is_file():
        sys.exit(f"WV envelope not found: {p}\n"
                 f"run analysis/wv_scope/build_envelope.py first "
                 f"(reproduce.sh does this before the figures).")
    gj = json.loads(p.read_text(encoding="utf-8"))
    geom = unary_union([shape(f["geometry"]) for f in gj["features"]])
    _WV_ENVELOPE.update(key=key, geom=geom)
    return geom


def envelope_display_geometry(envelope):
    """A drawing-only copy of the envelope: exterior rings, no interior holes.

    The analytic envelope keeps its holes: an unoccupied cell inside the covered
    area is a real sampling gap and stays out of the clip and the counts. Drawn,
    the holes put a hexagonal ring around every isolated gap, which reads as noise,
    and the halves of the cells split at +/-180 leave the cut visible as a
    meridian-aligned edge. The panels therefore draw this copy and compute on the
    original.

    The cells crossing +/-180 need no repair here: build_envelope.py cuts them along the
    meridian."""
    from shapely.geometry import Polygon, MultiPolygon
    parts = [g for g in getattr(envelope, "geoms", [envelope])
             if g.geom_type == "Polygon"]
    return MultiPolygon([Polygon(p.exterior) for p in parts])


def clip_box_to_ocean(lat_min, lat_max, lon_min, lon_max):
    """A study-region box with land removed. The clip is against all ocean,
    marginal seas included, so a study region in a marginal sea survives and the
    panel keeps the most heavily studied regions."""
    from shapely.geometry import box
    if lon_max < lon_min:
        print(f"[literature] WARNING antimeridian-crossing box "
              f"({lon_min}..{lon_max}) drawn unsplit; check the workbook")
    return box(lon_min, lat_min, lon_max, lat_max).difference(_get_land_geometry())


def clip_box_to_envelope(lat_min, lat_max, lon_min, lon_max, envelope):
    """A study-region box intersected with the WV envelope. The envelope is already
    land-clipped, so the result is inside both the coastline and the area wave mode
    observes. Returns a possibly empty geometry. An empty result is a region
    wholly outside WV's reach; the caller still draws the region's ocean outline,
    so it is present but unfilled."""
    from shapely.geometry import box
    if lon_max < lon_min:
        print(f"[literature] WARNING antimeridian-crossing box "
              f"({lon_min}..{lon_max}) drawn unsplit; check the workbook")
    return box(lon_min, lat_min, lon_max, lat_max).intersection(envelope)


def cells_touching_box(lat_min, lat_max, lon_min, lon_max, res):
    """H3 cells at res that an axis-aligned lat/lon box occupies. Polygon fill gets
    the interior for boxes larger than a cell; corners and centre get the containing
    cell when the box is sub-cell (fill returns nothing), so it is correct for study
    regions (often super-cell) and small footprints alike."""
    import h3
    ring = [(lat_min, lon_min), (lat_min, lon_max),
            (lat_max, lon_max), (lat_max, lon_min)]
    cells = set(h3.polygon_to_cells(h3.LatLngPoly(ring), res))
    pts = ring + [((lat_min + lat_max) / 2.0, (lon_min + lon_max) / 2.0)]
    cells.update(h3.latlng_to_cell(float(a), float(((o + 180.0) % 360.0) - 180.0), res)
                 for a, o in pts)
    return cells


def footprint_cells(lat, lon, footprint_km, res):
    """Open-ocean reach numerator for the WV layer: the H3 cells the vignette
    footprints occupy (each a footprint_km cos-corrected square), unioned. Footprints
    are sub-cell at the reach resolutions, so the occupied cells are those containing
    the square's corners and centre, the extent->cells rule of cells_touching_box
    applied to the footprint."""
    import h3
    half_lat = (footprint_km / 2.0) / EARTH_R_KM * (180.0 / np.pi)
    occupied = set()
    for a, o in zip(lat, lon):
        hlon = half_lat / max(np.cos(np.radians(a)), 0.05)
        for pa, po in ((a - half_lat, o - hlon), (a - half_lat, o + hlon),
                       (a + half_lat, o + hlon), (a + half_lat, o - hlon), (a, o)):
            occupied.add(h3.latlng_to_cell(float(pa), float(((po + 180.0) % 360.0) - 180.0), res))
    return occupied


def box_cells(boxes, res):
    """Open-ocean reach numerator for the literature layer: the H3 cells the study
    region boxes occupy, unioned. `boxes` is the frame from load_literature_data."""
    occupied = set()
    for _, b in boxes.iterrows():
        occupied |= cells_touching_box(b["lat_min"], b["lat_max"],
                                       b["lon_min"], b["lon_max"], res)
    return occupied


def open_ocean_area_km2(sample_deg, exclude_names, world_seas_shp=None):
    """Cos-weighted area (km^2) of the open ocean: World Seas IHO v3 minus the
    marginal/enclosed seas, integrated over the same grid the reach denominator
    uses, with no H3 tiling. The single area denominator for the imaged-area %s."""
    geom, _kept, _dropped = open_ocean_geometry(exclude_names, world_seas_shp)
    lons = np.arange(-180.0, 180.0, sample_deg)
    lats = np.arange(-85.0, 85.0, sample_deg)
    LON, LAT = np.meshgrid(lons, lats)
    x, y = LON.ravel(), LAT.ravel()
    try:
        from shapely import contains_xy
        inside = contains_xy(geom, x, y)
    except Exception:
        from shapely.vectorized import contains
        inside = contains(geom, x, y)
    cell = (EARTH_R_KM ** 2) * np.radians(sample_deg) ** 2 * np.cos(np.radians(y[inside]))
    return float(cell.sum())


# ---------------------------------------------------------------------------
# Footprint geometry and sensed area
# ---------------------------------------------------------------------------

def footprint_polys(lat, lon, footprint_km):
    """One nominal square per vignette, footprint_km on a side in true ground
    distance (fixed in latitude, cos-corrected in longitude). Squares crossing
    +/-180 are emitted twice (shifted +/-360) so each copy lands on one side and
    the off-map half is clipped, which keeps the square from smearing across the
    map at the dateline."""
    half_lat = (footprint_km / 2.0) / EARTH_R_KM * (180.0 / np.pi)
    cosl = np.clip(np.cos(np.radians(lat)), 0.05, None)
    half_lon = half_lat / cosl
    lat0, lat1 = lat - half_lat, lat + half_lat
    lon0, lon1 = lon - half_lon, lon + half_lon
    polys = []
    for a0, a1, o0, o1 in zip(lat0, lat1, lon0, lon1):
        if o0 < -180.0 or o1 > 180.0:
            e0, e1 = (o0 + 360.0) % 360.0, (o1 + 360.0) % 360.0
            if e1 < e0:
                e1 += 360.0
            polys.append([(e0, a0), (e0, a1), (e1, a1), (e1, a0)])
            polys.append([(e0 - 360.0, a0), (e0 - 360.0, a1),
                          (e1 - 360.0, a1), (e1 - 360.0, a0)])
        else:
            polys.append([(o0, a0), (o0, a1), (o1, a1), (o1, a0)])
    return polys


def footprint_sensed_area(lat, lon, footprint_km, fill_res=7):
    """True sensed area = geometric union of the footprints (overlap merged, a
    patch imaged many times counts once), via fine H3 fill. Converges below the
    footprint scale."""
    import h3
    cell_km2 = h3.average_hexagon_area(fill_res, unit="km^2")
    half_lat = (footprint_km / 2.0) / EARTH_R_KM * (180.0 / np.pi)
    occupied = set()
    for a, o in zip(lat, lon):
        hlon = half_lat / max(np.cos(np.radians(a)), 0.05)
        ring = [(a - half_lat, o - hlon), (a - half_lat, o + hlon),
                (a + half_lat, o + hlon), (a + half_lat, o - hlon)]
        occupied.update(h3.polygon_to_cells(h3.LatLngPoly(ring), fill_res))
    union_km2 = len(occupied) * cell_km2
    return {"union_km2": union_km2, "pct_ocean": 100.0 * union_km2 / OCEAN_KM2,
            "fill_res": fill_res, "n_cells": len(occupied)}


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------

def setup_panel(ax, style=STYLE):
    ax.set_global()
    # Features built explicitly at COASTLINE_RES rather than via cfeature.OCEAN /
    # cfeature.LAND / cfeature.BORDERS, whose defaults are 110m: the drawn coast has
    # to be the same geometry the clipping and the on-land mask use.
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "ocean", COASTLINE_RES),
                   facecolor=style["ocean_colour"], edgecolor="none", zorder=0)
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "land", COASTLINE_RES),
                   facecolor=style["land_colour"],
                   edgecolor=style["coastline_colour"],
                   linewidth=style["coastline_width"], zorder=1)
    ax.add_feature(cfeature.NaturalEarthFeature("cultural",
                                                "admin_0_boundary_lines_land",
                                                COASTLINE_RES),
                   facecolor="none", linewidth=1.0,
                   edgecolor=style["coastline_colour"], zorder=1)
    # Reference grid, lifted above the footprint/hexbin layer: under the data it is
    # painted over on panel a.
    gl = ax.gridlines(draw_labels=False, linewidth=1.0,
                      color=style["gridline_colour"],
                      alpha=style["gridline_alpha"], zorder=3.5)
    gl.xlocator = plt.FixedLocator(range(-180, 181, 30))
    gl.ylocator = plt.FixedLocator(range(-60, 61, 30))
    glab = ax.gridlines(draw_labels=["bottom"], linewidth=0, alpha=0, zorder=2)
    glab.xlocator = plt.FixedLocator(range(-180, 181, 60))
    glab.top_labels = False
    glab.right_labels = False
    glab.xformatter = LongitudeFormatter()
    glab.xlabel_style = {"size": 8, "color": style["panel_label_colour"]}
    # Latitude labels on the left edge, placed explicitly: cartopy drops most of
    # them on Robinson (only 0 and 30N came through with auto-placement).
    for _lat in (-60, -30, 0, 30, 60):
        _suf = "N" if _lat > 0 else "S" if _lat < 0 else ""
        ax.annotate(f"{abs(_lat)}\u00b0{_suf}",
                    # Half a degree inside the left edge, which follows the seam.
                    xy=(SEAM_LONGITUDE + 0.5, _lat), xycoords=ccrs.PlateCarree()._as_mpl_transform(ax),
                    xytext=(-8, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=8,
                    color=style["panel_label_colour"], annotation_clip=False, zorder=5)


def plot_literature_boxes(ax, df, style=STYLE, envelope=None, show_envelope=True):
    """Study regions as their declared footprints, clipped to the WV coverage
    envelope (which is itself land-clipped), with the envelope outlined.

    The clip shows the prior record over the ocean wave mode observes, so the
    comparison is like for like. Regions that clip away entirely are counted.

    Pass envelope=False to fall back to unclipped rectangles."""
    src = ccrs.PlateCarree()
    if envelope is None and show_envelope is not False:
        envelope = load_wv_envelope()

    n_clipped_out = 0
    if envelope is None or envelope is False:
        for _, row in df.iterrows():
            ax.add_patch(mpatches.Rectangle(
                (row["lon_min"], row["lat_min"]),
                row["lon_max"] - row["lon_min"], row["lat_max"] - row["lat_min"],
                facecolor=style["lit_box_facecolour"], edgecolor=style["lit_box_edgecolour"],
                alpha=style["lit_box_alpha"], linewidth=style["lit_box_linewidth"],
                transform=src, zorder=3))
    else:
        outlines, fills, n_unfilled = [], [], 0
        for _, row in df.iterrows():
            sea = clip_box_to_ocean(row["lat_min"], row["lat_max"],
                                    row["lon_min"], row["lon_max"])
            if not sea.is_empty:
                outlines.append(sea)
            else:
                # Wholly land at the coastline resolution in use. Real for a
                # fjord or an estuary. A coarse coastline can also swallow a
                # near-shore box, so the region is named in the log.
                print(f"  [literature] WARNING region {row['paper_id']!r} "
                      f"({str(row['region'])[:50]}) is wholly land after the "
                      f"coastline clip; not drawn")
            g = clip_box_to_envelope(row["lat_min"], row["lat_max"],
                                     row["lon_min"], row["lon_max"], envelope)
            if g.is_empty:
                n_clipped_out += 1
            else:
                fills.append(g)
        n_unfilled = n_clipped_out
        if show_envelope:
            ax.add_geometries([envelope_display_geometry(envelope)], crs=src,
                              facecolor=style["envelope_facecolour"],
                              alpha=style["envelope_facealpha"],
                              edgecolor="none", zorder=3.15)
        # Every region keeps its ocean outline; only the part wave mode observes is
        # filled. A South China Sea box therefore reads as studied but unobserved.
        if outlines:
            ax.add_geometries(outlines, crs=src, facecolor="none",
                              edgecolor=style["lit_box_edgecolour"],
                              linewidth=style["lit_box_linewidth"], zorder=3.3)
        if fills:
            ax.add_geometries(fills, crs=src,
                              facecolor=style["lit_box_facecolour"],
                              edgecolor="none", alpha=style["lit_box_alpha"],
                              zorder=3.25)
        print(f"  [literature] {len(outlines)} regions outlined (clipped to land); "
              f"{len(fills)} filled inside the WV envelope, {n_unfilled} unfilled")

    proxies = [mpatches.Patch(facecolor=style["lit_box_facecolour"],
                              edgecolor=style["lit_box_edgecolour"],
                              alpha=style["lit_box_alpha"],
                              linewidth=style["lit_box_linewidth"],
                              label="Published study area")]
    if envelope is not None and envelope is not False and show_envelope:
        proxies.append(mpatches.Patch(facecolor="none",
                                      edgecolor=style["lit_box_edgecolour"],
                                      linewidth=style["lit_box_linewidth"],
                                      label="Outside WV coverage"))
        proxies.append(mpatches.Patch(facecolor=style["envelope_facecolour"],
                                      alpha=style["envelope_facealpha"],
                                      edgecolor="none",
                                      label="WV coverage envelope"))
    leg = ax.legend(handles=proxies, loc="upper right", frameon=True, fontsize=8,
                    facecolor="white", edgecolor="#cccccc", framealpha=0.8,
                    bbox_to_anchor=(1.0, 0.010))
    for txt in leg.get_texts():
        txt.set_color(style["panel_label_colour"])


def plot_archive_footprint(ax, df, footprint_km, fill_res, style=STYLE,
                           show_positives=True, show_coverage=True):
    """Every vignette as its nominal footprint (light blue); with show_positives,
    the human-confirmed-positive subset overlaid in red. Returns the sensed-area
    dict."""
    lat, lon = df["lat"].to_numpy(), df["lon"].to_numpy()
    ax.add_collection(PolyCollection(
        footprint_polys(lat, lon, footprint_km), facecolors=style["footprint_colour"],
        edgecolors="none", linewidths=0, alpha=1.0, antialiaseds=False,
        transform=ccrs.PlateCarree(), zorder=3, rasterized=True))

    n_pos = 0
    if show_positives and "human_positive" in df.columns:
        m = df["human_positive"].to_numpy(dtype=bool)
        n_pos = int(m.sum())
        if n_pos:
            ax.add_collection(PolyCollection(
                footprint_polys(lat[m], lon[m], footprint_km),
                facecolors=style["footprint_validated_colour"], edgecolors="none",
                linewidths=0, alpha=1.0, antialiaseds=False,
                transform=ccrs.PlateCarree(), zorder=4, rasterized=True))

    t0 = time.perf_counter()
    cov = footprint_sensed_area(lat, lon, footprint_km, fill_res=fill_res)
    print(f"  [footprint] sensed area computed in {time.perf_counter() - t0:.0f}s")
    print(f"  [footprint] {cov['union_km2']:,.0f} km2 = {cov['pct_ocean']:.1f}% of ocean "
          f"(union, H3 r{cov['fill_res']} fill)")

    proxies = [mpatches.Patch(facecolor=style["footprint_colour"], edgecolor="none",
                              label="WV vignette")]
    if show_positives and n_pos:
        proxies.append(mpatches.Patch(facecolor=style["footprint_validated_colour"],
                                      edgecolor="none", label="Confirmed positive"))
    # Below the map and hard right, matching the envelope figure.
    leg = ax.legend(handles=proxies, loc="upper right", frameon=True, fontsize=8,
                    facecolor="white", edgecolor="#cccccc", framealpha=0.8,
                    bbox_to_anchor=(1.0, -0.005))
    for txt in leg.get_texts():
        txt.set_color(style["panel_label_colour"])

    cov = dict(cov)
    cov["n_positive"] = n_pos
    return cov


def plot_archive_h3(ax, df, res, style=STYLE, cax=None, noun="WV vignettes",
                    show_coverage=True, ocean_sample_deg=0.25, orientation="vertical"):
    """Points binned to equal-area H3 hexagons, log-coloured by count. With
    show_coverage, returns and captions the ocean-cell coverage fraction; without
    it, just per-cell density (the positive hotspot panel). Antimeridian cells are
    drawn on both sides. Returns a dict of the cell statistics."""
    import h3
    lat, lon = df["lat"].to_numpy(), df["lon"].to_numpy()
    counts = h3_count_cells(lat, lon, res)
    if not counts:
        print(f"  [H3 r{res}] no {noun} to plot.")
        return None

    polys, vals, split = [], [], 0
    for c, n in counts.items():
        b = h3.cell_to_boundary(c)
        lons_b = np.array([v[1] for v in b])
        lats_b = np.array([v[0] for v in b])
        if lons_b.max() - lons_b.min() > 180:
            polys.append(np.column_stack([np.where(lons_b < 0, lons_b + 360, lons_b), lats_b]))
            vals.append(n)
            polys.append(np.column_stack([np.where(lons_b > 0, lons_b - 360, lons_b), lats_b]))
            vals.append(n)
            split += 1
            continue
        polys.append(np.column_stack([lons_b, lats_b]))
        vals.append(n)
    vals = np.array(vals)

    vmax = max(float(np.percentile(vals, 99)) if vals.size else 1.0, 2.0)
    pc = PolyCollection(polys, array=vals, cmap=style["density_cmap"],
                        norm=LogNorm(vmin=1, vmax=vmax), transform=ccrs.PlateCarree(),
                        edgecolors="none", linewidths=0, zorder=3)
    ax.add_collection(pc)

    if cax is not None:
        cbar = ax.figure.colorbar(pc, cax=cax, extend="max", orientation=orientation)
        cbar.set_label(f"{noun} per H3 r{res} cell", fontsize=8,
                       color=style["panel_label_colour"])
        cbar.ax.tick_params(labelsize=8, colors=style["panel_label_colour"])
        # 1-2-5 per decade while labels are short; decade values only from 1,000 up, where
        # each label is five characters on the same log spacing and 1,000 / 2,000 collide
        # (Fig. 1b).
        decade, ticks = 0, []
        while 10 ** decade <= vmax:
            for mant in ((1, 2, 5) if decade < 3 else (1,)):
                v = mant * 10 ** decade
                if 1 <= v <= vmax:
                    ticks.append(v)
            decade += 1
        cbar.set_ticks(ticks)
        cbar_axis = cbar.ax.xaxis if orientation == "horizontal" else cbar.ax.yaxis
        cbar_axis.set_major_formatter(FuncFormatter(lambda v, _p: f"{int(round(v)):,}"))
        cbar_axis.set_minor_formatter(NullFormatter())

    occupied = set(counts)
    cnt_arr = np.array(list(counts.values()))
    print(f"  [H3 r{res}] occupied cells: {len(occupied):,} ({split} split at antimeridian)")
    print(f"  [H3 r{res}] per-cell counts: min={cnt_arr.min()} "
          f"median={int(np.median(cnt_arr))} p99={int(np.percentile(cnt_arr, 99))} "
          f"max={cnt_arr.max()} (colourbar caps at p99={int(vmax)})")

    stats = {"h3_res": res, "occupied_cells": len(occupied),
             "cell_count_max": int(cnt_arr.max())}
    if show_coverage:
        ocean_cells = _h3_ocean_cells(res, ocean_sample_deg)
        rs = h3_reach_stats(occupied, res, ocean_cells)
        occ, denom, pct = rs["ocean_cells_touched"], rs["ocean_cells_total"], rs["reach_pct"]
        print(f"  [H3 r{res}] ocean coverage: {occ:,} / {denom:,} ocean cells = {pct:.1f}%")
        stats.update(ocean_cells_total=denom, ocean_cells_touched=occ, ocean_coverage_pct=pct)
    return stats


def describe_time_span(df):
    if "datetime" not in df.columns or df["datetime"].isna().all():
        return None
    t_min, t_max = df["datetime"].min(), df["datetime"].max()
    days = (t_max - t_min).days
    if days < 1:
        return "under a day"
    if days < 14:
        return f"{days} days"
    if days < 60:
        w = round(days / 7)
        return f"{w} week{'s' if w != 1 else ''}"
    if days < 365:
        m = round(days / 30.44)
        return f"{m} month{'s' if m != 1 else ''}"
    if days < 730:
        return "1 year"
    return f"{t_min.year}\u2013{t_max.year}"
