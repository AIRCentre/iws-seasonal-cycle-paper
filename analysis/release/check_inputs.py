#!/usr/bin/env python3
"""Check the public inputs by a hash of the data they hold.

A file downloaded again from its source can differ from the one the article used and still hold the
same field: an ARMOR3D subset written later differs in a few hundred bytes of its HDF5 structure, with
every array and attribute equal. So each input is checked by a hash of what the analysis reads:

  netcdf     every dataset (variables and coordinates), in name order: its name, type and shape,
             the attributes that give its values their meaning (units, calendar, scale_factor,
             add_offset, _FillValue, missing_value), and its raw values, little-endian; netCDF-4
             through h5py, netCDF-3 through scipy
  shapefile  the .shp (the geometry), the field definitions and records of the .dbf (not its header,
             which carries a write date), and the .prj

The expected hashes are in input_data.tsv beside this script, with each file's SHA-256 for reference;
both are those of the files the article used. Natural Earth is found through cartopy, which downloads
it on first use.

    python analysis/release/check_inputs.py --selftest
    "$MLD_VENV/bin/python" analysis/release/check_inputs.py mld     the three MLD files (needs h5py)
    python analysis/release/check_inputs.py maps                      World Seas and Natural Earth
    python analysis/release/check_inputs.py --write mld|maps          rewrite a group's rows from the files in place

Exits 1 when a file is missing or its data differ, naming it.
"""

import argparse
import csv
import hashlib
import struct
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TABLE = Path(__file__).resolve().parent / "input_data.tsv"
COLUMNS = ["name", "group", "kind", "path", "data_sha256", "file_sha256"]
VALUE_ATTRS = ("units", "calendar", "scale_factor", "add_offset", "_FillValue", "missing_value")
# (name, kind, path): a path from the repository root, or resolution/category/name for Natural Earth
INPUTS = {
    "mld": [("armor3d_rep", "netcdf", "data/mld/armor3d_mld_rep_201707_202505.nc"),
            ("armor3d_nrt", "netcdf", "data/mld/armor3d_mld_nrt_202408_202609.nc"),
            ("dbm2023", "netcdf", "data/mld/dbm2023/mld_dr003_ref10m_v2023.nc")],
    "maps": [("world_seas", "shapefile", "data/external/World_Seas_IHO_v3/World_Seas_IHO_v3.shp"),
             ("ne_50m_land", "natural_earth", "50m/physical/land"),
             ("ne_50m_ocean", "natural_earth", "50m/physical/ocean"),
             ("ne_50m_coastline", "natural_earth", "50m/physical/coastline"),
             ("ne_50m_admin_0_boundary_lines_land", "natural_earth", "50m/cultural/admin_0_boundary_lines_land")],
}
SLOW_S = 5.0   # report a file's time past this


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def norm(v):
    """An attribute value as stable text: bytes decoded, arrays and numpy scalars as Python values."""
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if hasattr(v, "tolist"):
        return repr(v.tolist())
    return repr(v)


def dataset_update(h, name, x, attrs):
    """One dataset into the hash: name, dtype, shape, the value attributes, the raw values."""
    import numpy as np
    x = np.ascontiguousarray(x)
    # byte order belongs to the file; the values are hashed little-endian
    if x.dtype.byteorder == ">":
        x = x.astype(x.dtype.newbyteorder("<"))
    h.update(f"{name}|{x.dtype.kind}{x.dtype.itemsize}|{x.shape}\n".encode())
    for k in VALUE_ATTRS:
        if k in attrs:
            h.update(f"{k}={norm(attrs[k])}\n".encode())
    h.update(x.tobytes())


def netcdf_hash(path):
    """(hash, number of datasets) of a netCDF file: netCDF-4 through h5py, netCDF-3 (classic) through
    scipy, the way the sampler's xarray reads each."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        magic = fh.read(4)
    if magic[:3] == b"CDF":
        from scipy.io import netcdf_file
        with netcdf_file(path, "r", mmap=False, maskandscale=False) as f:
            names = sorted(f.variables)
            for n in names:
                v = f.variables[n]
                dataset_update(h, n, v.data, v._attributes)
        return h.hexdigest(), len(names)
    import h5py
    names = []
    with h5py.File(path, "r") as f:
        f.visititems(lambda n, o: names.append(n) if isinstance(o, h5py.Dataset) else None)
        for n in sorted(names):
            dataset_update(h, n, f[n][()], f[n].attrs)
    return h.hexdigest(), len(names)


def dbf_content(path):
    """(field definitions, records) of a dBASE file: the header's date, counts and reserved bytes left out."""
    raw = Path(path).read_bytes()
    n_rec, head_len, rec_len = struct.unpack("<IHH", raw[4:12])
    if head_len < 33 or raw[head_len - 1] != 0x0D:
        raise ValueError(f"{path}: no field terminator at byte {head_len - 1}")
    fields = []
    for off in range(32, head_len - 1, 32):
        d = raw[off:off + 32]
        fields.append((d[:11].rstrip(b"\0").decode("ascii", "replace"), chr(d[11]), d[16], d[17]))
    records = raw[head_len:head_len + n_rec * rec_len]
    if len(records) != n_rec * rec_len:
        raise ValueError(f"{path}: {len(records)} bytes of records, the header says {n_rec} x {rec_len}")
    return fields, records


def shapefile_hash(shp):
    """(hash, number of records) of a shapefile: .shp bytes, .dbf fields and records, .prj text."""
    shp = Path(shp)
    h = hashlib.sha256()
    h.update(b"shp\n")
    with open(shp, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    fields, records = dbf_content(shp.with_suffix(".dbf"))
    h.update(b"dbf\n" + repr(fields).encode() + b"\n")
    h.update(records)
    prj = shp.with_suffix(".prj")
    if prj.exists():
        h.update(b"prj\n" + prj.read_text(encoding="utf-8", errors="replace").strip().encode())
    rec_len = struct.unpack("<H", shp.with_suffix(".dbf").read_bytes()[10:12])[0]
    return h.hexdigest(), len(records) // rec_len if rec_len else 0


def locate(kind, path):
    if kind == "natural_earth":
        from cartopy.io.shapereader import natural_earth
        res, cat, name = path.split("/")
        return Path(natural_earth(resolution=res, category=cat, name=name))
    return ROOT / path


def measure(kind, path):
    """(file, data hash, file hash, count, unit, seconds) of one input."""
    t0 = time.time()
    f = locate(kind, path)
    if not f.exists():
        return f, None, None, 0, "", time.time() - t0
    if kind == "netcdf":
        d, n = netcdf_hash(f)
        unit = "datasets"
    else:
        d, n = shapefile_hash(f)
        unit = "records"
    return f, d, file_sha256(f), n, unit, time.time() - t0


def read_table():
    with open(TABLE, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    if not rows or list(rows[0]) != COLUMNS:
        sys.exit(f"refusing: {TABLE.name} columns are not {COLUMNS}")
    return {r["name"]: r for r in rows}


def check(group):
    table = read_table()
    want = [r for r in table.values() if r["group"] == group]
    names = [n for n, _, _ in INPUTS[group]]
    if sorted(r["name"] for r in want) != sorted(names):
        sys.exit(f"refusing: {TABLE.name} lists {sorted(r['name'] for r in want)} for {group}, the script {sorted(names)}")
    bad = 0
    for name, kind, path in INPUTS[group]:
        f, d, fs, n, unit, secs = measure(kind, path)
        rel = f.relative_to(ROOT) if f.is_relative_to(ROOT) else f
        took = f" ({secs:.1f}s)" if secs > SLOW_S else ""
        if d is None:
            print(f"[{group}] {name}: MISSING {rel}")
            bad += 1
            continue
        exp = table[name]
        if d != exp["data_sha256"]:
            print(f"[{group}] {name}: DATA DIFFER {rel}: {n:,} {unit}, data {d[:12]}, expected {exp['data_sha256'][:12]}{took}")
            bad += 1
            continue
        same_file = "the same file" if fs == exp["file_sha256"] else "a different file with the same data"
        print(f"[{group}] {name}: data match {rel}: {n:,} {unit}, data {d[:12]}; {same_file}{took}")
    print(f"=== {group}: {len(names) - bad} of {len(names)} inputs hold the article's data ===")
    return bad == 0


def write(group):
    table = read_table() if TABLE.exists() else {}
    for name, kind, path in INPUTS[group]:
        f, d, fs, n, unit, secs = measure(kind, path)
        if d is None:
            sys.exit(f"refusing: {f} is missing")
        table[name] = {"name": name, "group": group, "kind": kind, "path": path, "data_sha256": d, "file_sha256": fs}
        print(f"[write] {name}: {n:,} {unit}, data {d[:12]}, file {fs[:12]} ({secs:.1f}s)")
    order = [n for g in INPUTS for n, _, _ in INPUTS[g]]
    with open(TABLE, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for n in order:
            if n in table:
                w.writerow(table[n])
    print(f"=== wrote {TABLE.relative_to(ROOT)} ===")


def selftest():
    fails = []

    def ok(name, cond):
        print(f"  {name}: {'PASS' if cond else 'FAIL'}")
        if not cond:
            fails.append(name)

    def dbf(date, value):
        fields = [(b"NAME", b"C", 4)]
        head_len = 32 + 32 * len(fields) + 1
        rec_len = 1 + 4
        head = bytes([3]) + bytes(date) + struct.pack("<IHH", 1, head_len, rec_len) + bytes(20)
        desc = b"".join(n.ljust(11, b"\0") + t + bytes(4) + bytes([ln, 0]) + bytes(14) for n, t, ln in fields)
        return head + desc + b"\r" + b" " + value.ljust(4) + b"\x1a"

    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        for stem, date, value in (("a", (118, 10, 12), b"Sea"), ("b", (126, 11, 22), b"Sea"), ("c", (118, 10, 12), b"Bay")):
            (t / f"{stem}.shp").write_bytes(b"\x00\x00\x27\x0a" + bytes(96))
            (t / f"{stem}.dbf").write_bytes(dbf(date, value))
            (t / f"{stem}.prj").write_text('GEOGCS["WGS 84"]\n')
        ha, hb, hc = (shapefile_hash(t / f"{s}.shp")[0] for s in "abc")
        ok("shapefile: another write date, same data", ha == hb)
        ok("shapefile: another record, other data", ha != hc)
        ok("shapefile: one record counted", shapefile_hash(t / "a.shp")[1] == 1)
        (t / "c.prj").write_text('GEOGCS["other"]\n')
        (t / "c.dbf").write_bytes(dbf((118, 10, 12), b"Sea"))
        ok("shapefile: another projection, other data", shapefile_hash(t / "c.shp")[0] != ha)
        ok("attribute text", norm(b"m") == "m" and norm(1.5) == "1.5")
        try:
            import h5py
            import numpy as np
        except ImportError:
            print("  netcdf: skipped, no h5py in this environment")
        else:
            def nc(name, values, history, scale):
                with h5py.File(t / name, "w") as f:
                    f.attrs["history"] = history
                    d = f.create_dataset("mlotst", data=np.array(values, dtype="int16"))
                    d.attrs["scale_factor"] = scale
                    d.attrs["units"] = "m"
                    f.create_dataset("time", data=np.arange(3, dtype="int32")).attrs["units"] = "hours since 1950-01-01"
                return netcdf_hash(t / name)
            base = nc("a.nc", [1, 2, 3], "made once", 0.1)
            ok("netcdf: another history, same data", nc("b.nc", [1, 2, 3], "made again", 0.1) == base)
            ok("netcdf: another value, other data", nc("c.nc", [1, 2, 4], "made once", 0.1)[0] != base[0])
            ok("netcdf: another scale_factor, other data", nc("d.nc", [1, 2, 3], "made once", 0.2)[0] != base[0])
            ok("netcdf: two datasets", base[1] == 2)
            from scipy.io import netcdf_file
            for name, order in (("e.nc", "<"), ("f.nc", ">")):
                with netcdf_file(t / name, "w") as f:
                    f.createDimension("time", 3)
                    v = f.createVariable("mlotst", "h", ("time",))
                    v[:] = np.array([1, 2, 3], dtype=order + "i2")
                    v.scale_factor = 0.1
            ok("netcdf-3: read, same data either way it is written",
               netcdf_hash(t / "e.nc") == netcdf_hash(t / "f.nc") and netcdf_hash(t / "e.nc")[1] == 1)
    print(f"=== {'all passed' if not fails else str(len(fails)) + ' failed: ' + ', '.join(fails)} ===")
    return not fails


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group", nargs="?", choices=sorted(INPUTS))
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--write", action="store_true", help="rewrite the group's rows from the files in place")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.group is None:
        sys.exit("refusing: name a group, mld or maps")
    if a.write:
        write(a.group)
        return
    sys.exit(0 if check(a.group) else 1)


if __name__ == "__main__":
    main()
