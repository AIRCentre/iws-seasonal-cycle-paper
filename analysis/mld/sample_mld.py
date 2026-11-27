#!/usr/bin/env python3
"""
Attach mixed-layer depth to every vignette of the clean archive.

Each vignette takes the MLD of its own grid cell and month, from three fields:

  mld_rep_m    ARMOR3D monthly, reprocessed stream, 2017-07 to 2025-05: the primary field. The
               window starts with year 0.
  mld_nrt_m    ARMOR3D monthly, near-real-time stream, 2024-08 to 2026-09: the test of the later
               years; the months it shares with the reprocessed stream measure how far they differ
  mld_clim_m   de Boyer Montegut v2023 climatology, by calendar month: the cross-check

The sampler attaches the three values and fills nothing: a
vignette whose month a stream does not hold, or whose cell the field leaves empty (land in the
field's own mask, sea ice), carries no value from that field. Which vignettes an analysis keeps
is the completeness rule's, applied downstream. Cells are the nearest grid cell to our
centroid; no interpolation.

It runs in its own environment (analysis/mld/requirements.txt): ARMOR3D is netCDF-4, and the
analysis environment has no reader for it. The pipeline reads only the CSV this writes. So the script imports
nothing from figures/python/ (that module needs cartopy); the two hash helpers it uses are copied
from _isw_maps.py and must stay identical to them.

Inputs: data/derived/metadata_clean.csv.gz, checked against its provenance sidecar; the three MLD
files in data/mld/, each checked against data/mld/SHA256SUMS, so a replaced file cannot be read
silently.

Outputs, under data/derived/:
  metadata_mld.csv.gz            esa_id + the three MLD columns, in meters
  metadata_mld.provenance.csv    every input SHA, the output content SHA, every count below

Run:  python analysis/mld/sample_mld.py --selftest
      python analysis/mld/sample_mld.py
"""

import argparse
import gzip
import hashlib
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DERIVED_DIR = REPO_ROOT / "data" / "derived"
MLD_DIR = REPO_ROOT / "data" / "mld"
CLEAN = DERIVED_DIR / "metadata_clean.csv.gz"
CLEAN_PROV = DERIVED_DIR / "metadata_clean.provenance.csv"
SUMS = MLD_DIR / "SHA256SUMS"
OUT = DERIVED_DIR / "metadata_mld.csv.gz"
PROV_OUT = DERIVED_DIR / "metadata_mld.provenance.csv"

# name -> (file, variable, latitude name, longitude name, kind)
FIELDS = {
    "rep": (MLD_DIR / "armor3d_mld_rep_201707_202505.nc", "mlotst", "latitude", "longitude", "monthly"),
    "nrt": (MLD_DIR / "armor3d_mld_nrt_202408_202609.nc", "mlotst", "latitude", "longitude", "monthly"),
    "clim": (MLD_DIR / "dbm2023" / "mld_dr003_ref10m_v2023.nc", "mld_dr003", "lat", "lon", "climatology"),
}
COLS = {k: f"mld_{k}_m" for k in FIELDS}
# Share of vignettes, among those whose month a field holds, that must find a value in it. Our
# on-land drop and the field's land mask are different coasts, so
# some coastal vignettes will fall in a cell the field leaves empty.
MIN_VALUE = 0.90
# Day of the (non-leap) year each month starts on: the climatology's time is days since 1-1-1,
# centered in each month, so month k's value must fall inside month k.
MONTH_START = np.array([0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365])


# --- copied from figures/python/_isw_maps.py; keep identical ---

def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_of_gz_content(path):
    h = hashlib.sha256()
    with gzip.open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

# --- end of copy ---


def month_of(esa_id):
    # s1a-wv1-slc-vv-20210511t005758-... : the imagette start's YYYYMM sits at 15:21
    return esa_id.str.slice(15, 21)


def grid_index(values, coord, periodic=False):
    """Nearest cell on a regular 1-D grid. Returns the index and a mask of values off the grid.
    A periodic axis must close the circle, so 179.99 and -179.99 find neighboring cells."""
    coord = np.asarray(coord, dtype=float)
    step = np.diff(coord)
    if len(coord) < 2 or not np.allclose(step, step[0], rtol=0, atol=1e-6 * abs(step[0])):
        raise ValueError("grid is not regular")
    d, n = step[0], len(coord)
    v = np.asarray(values, dtype=float)
    if periodic:
        if not np.isclose(n * abs(d), 360.0):
            raise ValueError(f"periodic axis spans {n * abs(d):g} degrees, not 360")
        k = np.mod(np.rint(np.mod(v - coord[0], 360.0) / d), n)
        off = ~np.isfinite(v)
    else:
        k = np.rint((v - coord[0]) / d)
        off = ~np.isfinite(v) | (k < 0) | (k > n - 1)
    k = np.where(off, 0, k).astype(np.int64)
    return k, off


def stream_months(times):
    """YYYYMM per time step of a monthly stream; refuses a month that appears twice."""
    ym = pd.DatetimeIndex(times).strftime("%Y%m").tolist()
    if len(set(ym)) != len(ym):
        raise ValueError(f"a month appears twice: {ym}")
    return ym


def clim_months(days):
    """Calendar month (1-12) per time step of the climatology; refuses an order it cannot verify."""
    days = np.asarray(days, dtype=float)
    if len(days) != 12:
        raise ValueError(f"{len(days)} time steps, not 12")
    for k, v in enumerate(days):
        if not MONTH_START[k] <= v < MONTH_START[k + 1]:
            raise ValueError(f"time step {k} is day {v:g}, not inside month {k + 1}")
    return list(range(1, 13))


def sample(months, ki, kj, off, keys, get_map):
    """MLD per vignette from one field. months: each vignette's key into the field (YYYYMM or
    calendar month); keys: the field's key per time step; get_map(t): the 2-D (lat, lon) map."""
    out = np.full(len(months), np.nan, dtype=np.float32)
    pos = {key: t for t, key in enumerate(keys)}
    in_span = np.asarray(pd.Series(months).isin(pos.keys()))
    for key, idx in pd.Series(np.arange(len(months)))[in_span & ~off].groupby(
            np.asarray(months)[in_span & ~off]):
        a = np.asarray(get_map(pos[key]), dtype=np.float32)
        out[idx.to_numpy()] = a[ki[idx], kj[idx]]
    return out, in_span


def selftest():
    import tempfile
    n = 0

    lat = np.array([-1.0, 0.0, 1.0])
    k, off = grid_index([0.4, -1.4, 1.6, np.nan], lat)
    assert k[0] == 1 and k[1] == 0 and off.tolist() == [False, False, True, True], (k, off); n += 1
    lon = np.arange(-179.5, 180.0, 1.0)
    k, off = grid_index([179.9, -179.9, 0.2, -0.2], lon, periodic=True)
    assert k.tolist() == [359, 0, 180, 179] and not off.any(), k; n += 1
    armor = np.arange(-179.9375, 180.0, 0.125)
    k, _ = grid_index([179.99, -180.0, 179.9375], armor, periodic=True)
    assert k[0] == 2879 and k[1] == 0 and k[2] == 2879, k; n += 1
    for bad in (np.array([0.0, 1.0, 3.0]),):
        try:
            grid_index([0.5], bad)
        except ValueError:
            n += 1
        else:
            raise AssertionError("an irregular grid was not refused")
    try:
        grid_index([0.5], np.arange(0.0, 180.0, 1.0), periodic=True)
    except ValueError:
        n += 1
    else:
        raise AssertionError("a periodic axis short of 360 was not refused")

    assert stream_months(np.array(["2021-05-01", "2021-06-01"], dtype="datetime64[ns]")) == \
        ["202105", "202106"]; n += 1
    try:
        stream_months(np.array(["2021-05-01", "2021-05-16"], dtype="datetime64[ns]"))
    except ValueError:
        n += 1
    else:
        raise AssertionError("a repeated month was not refused")
    mid = (MONTH_START[:-1] + MONTH_START[1:]) / 2
    assert clim_months(mid) == list(range(1, 13)); n += 1
    try:
        clim_months(mid[::-1])
    except ValueError:
        n += 1
    else:
        raise AssertionError("a climatology out of month order was not refused")

    # Two months of a 3 x 4 map; cell (1, 2) empty in the first.
    maps = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    maps[0, 1, 2] = np.nan
    months = ["202105", "202105", "202106", "202107", "202105"]
    ki = np.array([0, 1, 2, 0, 0])
    kj = np.array([3, 2, 1, 0, 0])
    off = np.array([False, False, False, False, True])
    v, in_span = sample(months, ki, kj, off, ["202105", "202106"], lambda t: maps[t])
    assert v[0] == 3.0 and np.isnan(v[1]) and v[2] == 12 + 9; n += 1
    assert np.isnan(v[3]) and not in_span[3]; n += 1  # month the stream does not hold
    assert np.isnan(v[4]) and in_span[4]; n += 1      # off the grid
    assert in_span.tolist() == [True, True, True, False, True]; n += 1

    ids = pd.Series(["s1a-wv1-slc-vv-20210531t235958-20210601t000001-037833-047721-001"])
    assert month_of(ids).iloc[0] == "202105"; n += 1

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "x.csv.gz"
        with gzip.open(p, "wb") as fh:
            fh.write(b"a,b\n1,2\n")
        assert sha256_of_gz_content(p) == hashlib.sha256(b"a,b\n1,2\n").hexdigest(); n += 1
    print(f"selftest: {n} checks passed")


def check_clean():
    prov = pd.read_csv(CLEAN_PROV).set_index("metric")["value"]
    actual = sha256_of_gz_content(CLEAN)
    if actual != prov["output_clean_sha256"]:
        sys.exit(f"refusing: {CLEAN.name} content sha {actual[:12]} does not match its provenance "
                 f"{prov['output_clean_sha256'][:12]}; rebuild the clean archive first.")
    return actual, prov


def check_sums():
    """Each MLD file's SHA must match its line in data/mld/SHA256SUMS."""
    if not SUMS.is_file():
        sys.exit(f"refusing: {SUMS.relative_to(REPO_ROOT)} not found")
    rec = {}
    for line in SUMS.read_text().splitlines():
        if line.strip():
            h, p = line.split(maxsplit=1)
            rec[(REPO_ROOT / p.strip()).resolve()] = h
    shas = {}
    for name, (f, *_rest) in FIELDS.items():
        if not f.is_file():
            sys.exit(f"refusing: {f.relative_to(REPO_ROOT)} not found")
        sha = sha256_of(f)
        if f.resolve() not in rec:
            sys.exit(f"refusing: {f.relative_to(REPO_ROOT)} has no line in SHA256SUMS")
        if rec[f.resolve()] != sha:
            sys.exit(f"refusing: {f.name} sha {sha[:12]} does not match SHA256SUMS {rec[f.resolve()][:12]}")
        shas[name] = sha
    return shas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return

    try:
        import xarray as xr
        import h5netcdf  # noqa: F401  ARMOR3D, netCDF-4
        import scipy  # noqa: F401    the climatology, netCDF-3
    except ImportError as e:
        sys.exit(f"refusing: {e}. Install analysis/mld/requirements.txt; the climatology needs scipy.")

    t0 = time.time()
    clean_sha, clean_prov = check_clean()
    print(f"[input] {CLEAN.name} content sha {clean_sha[:12]}, matches its provenance")
    shas = check_sums()
    for name, (f, *_rest) in FIELDS.items():
        print(f"[input] {name:4s} {f.relative_to(REPO_ROOT)} sha {shas[name][:12]}, matches SHA256SUMS")

    clean = pd.read_csv(CLEAN, usecols=["esa_id", "lat", "lon"])
    if len(clean) != int(clean_prov["n_clean"]):
        sys.exit(f"refusing: read {len(clean):,} clean rows, provenance says {int(clean_prov['n_clean']):,}")
    ym = month_of(clean["esa_id"])
    cal = ym.str.slice(4, 6).astype(int)
    print(f"[input] {len(clean):,} clean vignettes, {ym.min()} to {ym.max()} ({time.time() - t0:.0f}s)")

    out = pd.DataFrame({"esa_id": clean["esa_id"]})
    stats, spans, low = {}, {}, []
    for name, (f, var, la, lo, kind) in FIELDS.items():
        ds = xr.open_dataset(f, decode_times=(kind == "monthly"))
        da = ds[var].transpose("time", la, lo)
        ki, off_i = grid_index(clean["lat"].to_numpy(), ds[la].values)
        kj, off_j = grid_index(clean["lon"].to_numpy(), ds[lo].values, periodic=True)
        off = off_i | off_j
        if kind == "monthly":
            keys = stream_months(ds["time"].values)
            months = ym.to_numpy()
        else:
            keys = clim_months(ds["time"].values)
            months = cal.to_numpy()
        v, in_span = sample(months, ki, kj, off, keys, lambda t: da.isel(time=t).values)
        ds.close()
        out[COLS[name]] = v
        n_span, n_val = int(in_span.sum()), int(np.isfinite(v).sum())
        share = n_val / n_span if n_span else 0.0
        stats[name] = {"n_in_span": n_span, "n_value": n_val, "n_off_grid": int((in_span & off).sum()),
                       "n_empty_cell": n_span - n_val - int((in_span & off).sum())}
        spans[name] = f"{keys[0]}:{keys[-1]}" if kind == "monthly" else "1:12"
        flag = "  <-- below floor" if share < MIN_VALUE else ""
        print(f"[{name}] {len(keys)} maps, {spans[name]}; {n_span:,} vignettes in span, "
              f"{n_val:,} with a value ({100 * share:.2f}%), {stats[name]['n_empty_cell']:,} in an empty "
              f"cell, {stats[name]['n_off_grid']:,} off the grid{flag}  ({time.time() - t0:.0f}s)")
        if share < MIN_VALUE:
            low.append(name)
        if kind == "monthly":
            per = pd.DataFrame({"m": months, "s": in_span, "v": np.isfinite(v)})[in_span]
            g = per.groupby("m")["v"].mean()
            print(f"[{name}] share with a value by month: lowest {g.idxmin()} {100 * g.min():.2f}%, "
                  f"highest {g.idxmax()} {100 * g.max():.2f}%")

    both = np.isfinite(out[COLS["rep"]]) & np.isfinite(out[COLS["nrt"]])
    d = (out.loc[both, COLS["nrt"]] - out.loc[both, COLS["rep"]]).to_numpy(dtype=float)
    ov = {"n_rep_nrt_both": int(both.sum())}
    if both.any():
        ov.update({"nrt_minus_rep_mean_m": f"{d.mean():.3f}", "nrt_minus_rep_median_m": f"{np.median(d):.3f}",
                   "abs_nrt_minus_rep_p95_m": f"{np.percentile(np.abs(d), 95):.3f}"})
        print(f"[overlap] {ov['n_rep_nrt_both']:,} vignettes with both streams: near-real-time minus "
              f"reprocessed, mean {ov['nrt_minus_rep_mean_m']} m, median {ov['nrt_minus_rep_median_m']} m, "
              f"|difference| p95 {ov['abs_nrt_minus_rep_p95_m']} m")

    if low:
        sys.exit(f"refusing: share with a value below {100 * MIN_VALUE:.0f}% in {low}")

    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".tmp.gz")
    out.to_csv(tmp, index=False, float_format="%.2f", compression="gzip")
    tmp.replace(OUT)
    out_sha = sha256_of_gz_content(OUT)
    with PROV_OUT.open("w") as fh:
        fh.write("metric,value\n")
        rows = [("run_utc", datetime.now(timezone.utc).isoformat(timespec="seconds")),
                ("input_clean", CLEAN.name), ("input_clean_sha256", clean_sha)]
        for name, (f, *_rest) in FIELDS.items():
            rows += [(f"input_{name}", f.relative_to(REPO_ROOT).as_posix()), (f"input_{name}_sha256", shas[name]),
                     (f"input_{name}_span", spans[name])]
        rows += [("output_mld", OUT.name), ("output_mld_sha256", out_sha), ("n_clean", len(clean))]
        for name, st in stats.items():
            rows += [(f"n_{name}_{k[2:]}", val) for k, val in st.items()]
        rows += list(ov.items())
        for k, val in rows:
            fh.write(f"{k},{val}\n")
    print(f"\n  mld        -> {OUT.relative_to(REPO_ROOT)}  ({OUT.stat().st_size / 1e6:.1f} MB)")
    print(f"  provenance -> {PROV_OUT.relative_to(REPO_ROOT)}")
    print(f"elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
