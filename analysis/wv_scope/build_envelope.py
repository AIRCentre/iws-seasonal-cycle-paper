#!/usr/bin/env python3
"""WV-mode coverage envelope (H3 r2) and the literature intersection.

Builds the empirical envelope of where Sentinel-1 wave mode acquires,
as the dissolved union of occupied H3 r2 cells, clipped to land. r2 is the
global-mapping resolution. An ISW is a moving feature, so an occupied cell
denotes an observed neighbourhood, and the envelope is a neighbourhood envelope
at 180 km grain.

Built from the whole archive: the envelope records where the acquisition plan
reaches, so it grows as the archive grows and is rebuilt on every run. The focus
year is also built and reported alongside as a sensitivity check. One complete
year touches fewer cells, and clipping the literature against the narrower
envelope would penalise study regions WV does sample, just not that year.

Second output is the reason the envelope exists: each literature study region
intersected against it, giving the fraction of every region that lies inside the
area WV can look at. That is what makes the prior-versus-survey comparison like
for like, and what lets the figures draw study boxes clipped to both land and the
envelope.

Writes the envelope GeoJSON to data/derived/ and its CSVs to analysis/wv_scope/output/.

Run:
    python3 analysis/wv_scope/build_envelope.py
    python3 analysis/wv_scope/build_envelope.py --year 2024 --res 2
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


def find_root(start):
    for c in [start] + list(start.parents):
        if (c / "paths.sh").exists():
            return c
    sys.exit("repo root not found (no paths.sh above this script)")


ROOT = find_root(Path(__file__).resolve().parent)
sys.path.insert(0, str(ROOT / "figures" / "python"))
import _isw_maps as M  # noqa: E402

OUTDIR = ROOT / "analysis" / "wv_scope" / "output"
DERIVED = ROOT / "data" / "derived"
FOOTPRINT_KM = 20.0        # nominal WV footprint side; matches compute_reach.py
OCEAN_SAMPLE_DEG = 0.25    # denominator grid step; matches compute_reach.py
# Kurekin et al. 2020, corpus paper 152: two boxes, the UK shelf and Hatton-Rockall.
# Results compares wave mode's sampling of its boxes with the rate it measured (registry,
# kurekin_boxes_confirmed_positives).
BOX_COUNT_PAPER = 152


def paper_box_counts(lat, lon, validated, positive, boxes):
    """Clean vignettes whose centroid lies in any of the boxes (bounds inclusive; a vignette on an edge two
    boxes share is counted once), and the reviewed and confirmed positives among them. A box whose minimum
    exceeds its maximum, as one crossing +/-180 does, is refused."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    inside = np.zeros(len(lat), dtype=bool)
    for b in boxes.itertuples():
        if b.lat_min > b.lat_max or b.lon_min > b.lon_max:
            raise ValueError(f"box {b.lat_min}..{b.lat_max}, {b.lon_min}..{b.lon_max} is not min <= max")
        inside |= (lat >= b.lat_min) & (lat <= b.lat_max) & (lon >= b.lon_min) & (lon <= b.lon_max)
    return {"boxes": len(boxes), "vignettes": int(inside.sum()),
            "reviewed": int(np.asarray(validated, dtype=bool)[inside].sum()),
            "positives": int(np.asarray(positive, dtype=bool)[inside].sum())}


def split_at_antimeridian(lons, lats):
    """A ring whose longitudes span more than 180 deg crosses +/-180: cut it along the meridian into
    its two halves. The ring is unwrapped east (negative longitudes + 360) and clipped to [0, 180], and
    unwrapped west (positive longitudes - 360) and clipped to [-180, 0], so each edge that crosses the
    meridian is cut where it meets it. Clamping the vertex longitudes to +/-180 instead keeps
    each clamped vertex at its own latitude: each half loses a triangle along 180 deg, and a
    half that clamping makes self-intersecting is dropped by the validity filter.
    Returns the polygonal parts of both halves."""
    from shapely.geometry import Polygon, box
    lons = np.asarray(lons, dtype=float)
    lats = np.asarray(lats, dtype=float)
    halves = (Polygon(zip(np.where(lons < 0, lons + 360.0, lons), lats)).intersection(box(0.0, -90.0, 180.0, 90.0)),
              Polygon(zip(np.where(lons > 0, lons - 360.0, lons), lats)).intersection(box(-180.0, -90.0, 0.0, 90.0)))
    return [p for h in halves for p in getattr(h, "geoms", [h]) if p.geom_type == "Polygon" and p.area > 0]


def cell_polygons(cells):
    """H3 cells -> shapely polygons in lon/lat, cutting any cell that straddles the antimeridian
    into its two halves so the dissolve does not produce a world-spanning smear. A cell holding a
    pole has no such cut and is refused; the archive reaches neither (it spans about 78 S to 75 N).
    An invalid polygon is refused, never dropped."""
    import h3
    from shapely.geometry import Polygon

    out = []
    for c in cells:
        r = h3.get_resolution(c)
        if c in (h3.latlng_to_cell(90.0, 0.0, r), h3.latlng_to_cell(-90.0, 0.0, r)):
            raise ValueError(f"cell {c} holds a pole; it has no lon/lat polygon to cut at +/-180")
        b = h3.cell_to_boundary(c)
        lats = np.array([v[0] for v in b])
        lons = np.array([v[1] for v in b])
        if lons.max() - lons.min() > 180.0:
            out.extend(split_at_antimeridian(lons, lats))
        else:
            out.append(Polygon(zip(lons, lats)))
    bad = [p for p in out if not p.is_valid or p.is_empty or p.area <= 0]
    if bad:
        raise ValueError(f"{len(bad)} cell polygon(s) invalid or empty; first at {bad[0].representative_point()}")
    return out


def selftest():
    """The cut against areas worked out in the test, and against the whole r2 grid."""
    import h3
    from shapely.geometry import Polygon
    fails = []

    def check(name, got, want, tol=1e-9):
        ok = np.allclose(got, want, atol=tol, rtol=0)
        print(f"  {name}: {'PASS' if ok else 'FAIL'}" + ("" if ok else f" (got {got}, want {want})"))
        if not ok:
            fails.append(name)

    # Triangle (170, 0), (-170, 5), (170, 10): unwrapped, (170, 0), (190, 5), (170, 10), area
    # 0.5 x 10 x 20 = 100. The meridian x = 180 meets its two slanted edges at y = 2.5 and 7.5. East
    # half: the trapezoid between x = 170 (height 10) and x = 180 (height 5), area 10 x (10 + 5) / 2 =
    # 75. West half: the triangle (-180, 2.5), (-170, 5), (-180, 7.5), area 0.5 x 5 x 10 = 25.
    # Clamping instead gives (170, 0), (180, 5), (170, 10) east and (-180, 0), (-170, 5), (-180, 10)
    # west: 50 and 50, the right total in the wrong places.
    h = split_at_antimeridian([170.0, -170.0, 170.0], [0.0, 5.0, 10.0])
    e = [p for p in h if p.centroid.x > 0]
    w = [p for p in h if p.centroid.x < 0]
    check("triangle: two halves", [len(e), len(w)], [1, 1])
    check("triangle: east half area", e[0].area, 75.0)
    check("triangle: west half area", w[0].area, 25.0)
    check("triangle: east half meets 180 at 2.5 and 7.5",
          sorted({round(y, 9) for x, y in e[0].exterior.coords if x == 180.0}), [2.5, 7.5])
    check("triangle: west half bounds", list(w[0].bounds), [-180.0, 2.5, -170.0, 7.5])
    # Square 175 to 185 (-175) by 0 to 4: 5 x 4 = 20 on each side.
    h = split_at_antimeridian([175.0, -175.0, -175.0, 175.0], [0.0, 0.0, 4.0, 4.0])
    check("square: halves 20 and 20", sorted(p.area for p in h), [20.0, 20.0])
    # Every r2 cell crossing +/-180, the poles' cells aside: the two halves sum to the unwrapped cell.
    worst, n = 0.0, 0
    poles = {h3.latlng_to_cell(90.0, 0.0, 2), h3.latlng_to_cell(-90.0, 0.0, 2)}
    for c in (k for r0 in h3.get_res0_cells() for k in h3.cell_to_children(r0, 2)):
        b = h3.cell_to_boundary(c)
        lats = np.array([v[0] for v in b])
        lons = np.array([v[1] for v in b])
        if lons.max() - lons.min() <= 180.0 or c in poles:
            continue
        whole = Polygon(zip(np.where(lons < 0, lons + 360.0, lons), lats)).area
        worst = max(worst, abs(sum(p.area for p in cell_polygons([c])) - whole))
        n += 1
    check(f"r2 grid: {n} cells crossing +/-180, halves sum to the cell", worst, 0.0, tol=1e-9)
    try:
        cell_polygons([h3.latlng_to_cell(90.0, 0.0, 2)])
        refused = False
    except ValueError:
        refused = True
    check("a pole cell is refused", float(refused), 1.0)
    # Paper 152's two boxes: A 48..65 N, 10 W..4 E; B 56.5..60 N, 24..10 W; they share lon -10.
    # (57, -10) on the shared edge: in both, counted once, reviewed. (57, -13.4) in B: reviewed, positive.
    # (50, 0) in A: not reviewed. (60, -24) B's corner, inclusive: reviewed, positive. (47.9, 0) south of
    # A; (61, -20) north of B and west of A: out. In: 4 vignettes, 3 reviewed, 2 positives.
    bx = pd.DataFrame({"lat_min": [48.0, 56.5], "lat_max": [65.0, 60.0],
                       "lon_min": [-10.0, -24.0], "lon_max": [4.0, -10.0]})
    got = paper_box_counts([57.0, 57.0, 50.0, 60.0, 47.9, 61.0], [-10.0, -13.4, 0.0, -24.0, 0.0, -20.0],
                           [True, True, False, True, True, True], [False, True, False, True, True, True], bx)
    check("paper boxes: boxes, vignettes, reviewed, positives",
          [got["boxes"], got["vignettes"], got["reviewed"], got["positives"]], [2, 4, 3, 2])
    try:
        paper_box_counts([0.0], [0.0], [True], [True],
                         pd.DataFrame({"lat_min": [0.0], "lat_max": [1.0], "lon_min": [170.0], "lon_max": [-170.0]}))
        refused = False
    except ValueError:
        refused = True
    check("a box with lon_min > lon_max is refused", float(refused), 1.0)
    print(f"=== {'all passed' if not fails else str(len(fails)) + ' failed: ' + ', '.join(fails)} ===")
    return not fails


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=2024,
                    help="sensitivity basis reported alongside the full archive "
                         "(default 2024, the one complete year)")
    ap.add_argument("--res", type=int, default=2,
                    help="H3 resolution (default 2, the global-mapping grain)")
    ap.add_argument("--clean", default=None)
    ap.add_argument("--literature", default=None)
    ap.add_argument("--selftest", action="store_true",
                    help="check the cut at +/-180 against known areas, then exit")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)

    t0 = time.perf_counter()
    from shapely.ops import unary_union
    from shapely.geometry import mapping

    res = args.res
    arch = M.load_clean_archive(M.resolve_clean(args.clean))
    boxes = M.load_literature_data(M.resolve_literature(args.literature))

    year = arch["datetime"].dt.year.to_numpy()
    sel = year == args.year
    n_bad = int(pd.isna(arch["datetime"]).sum())
    print(f"[envelope] focus year {args.year}: {int(sel.sum()):,} of {len(arch):,} "
          f"vignettes ({n_bad:,} with no parseable time)")
    if not sel.any():
        sys.exit(f"no vignettes in {args.year}")

    # extent-then-cells, the same rule compute_reach.py and the reach numerator
    # use: a vignette occupies the cells its 20 km footprint touches, not the one
    # cell its centroid lands in. Binning centroids instead gave a slightly
    # smaller envelope than the reach numerator it has to be consistent with.
    t_c = time.perf_counter()
    cells_year = M.footprint_cells(arch["lat"].to_numpy()[sel],
                                   arch["lon"].to_numpy()[sel], FOOTPRINT_KM, res)
    cells_all = M.footprint_cells(arch["lat"].to_numpy(),
                                  arch["lon"].to_numpy(), FOOTPRINT_KM, res)
    only_all = cells_all - cells_year
    print(f"[envelope] r{res} footprint cells: {len(cells_year):,} in {args.year}, "
          f"{len(cells_all):,} full archive "
          f"({len(only_all):,} cells the focus year misses, "
          f"{100 * len(only_all) / max(len(cells_all), 1):.1f}%) "
          f"in {time.perf_counter() - t_c:.0f}s")

    land = M._get_land_geometry()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    DERIVED.mkdir(parents=True, exist_ok=True)

    # Two candidate bases: the focus year (stable, one complete year) and the full
    # archive (the acquisition plan's reach so far, growing with the harvest).
    bases = [("full", cells_all), (str(args.year), cells_year)]
    envelopes = {}
    for label, cells in bases:
        t1 = time.perf_counter()
        try:
            env = unary_union(cell_polygons(cells)).difference(land)
        except ValueError as e:
            sys.exit(f"refusing: {e}")
        envelopes[label] = env
        tag = f"wv_envelope_{label}_r{res}"
        gj = {"type": "FeatureCollection", "features": [{
            "type": "Feature",
            "properties": {"source": "Sentinel-1 WV occupied H3 cells, dissolved, land-clipped",
                           "basis": label, "h3_res": res, "cells": len(cells),
                           "note": "neighbourhood envelope at H3 r%d grain, not sensed area" % res},
            "geometry": mapping(env)}]}
        geo_path = DERIVED / f"{tag}.geojson"
        geo_path.write_text(json.dumps(gj), encoding="utf-8")
        print(f"[envelope] {label:>4s}: {len(cells):,} cells -> "
              f"{len(getattr(env, 'geoms', [env])):,} parts in "
              f"{time.perf_counter() - t1:.1f}s -> {geo_path.name}")
    tag = f"wv_envelope_r{res}"

    # --- literature intersection: the point of the envelope ---
    t2 = time.perf_counter()
    rows, lit_cells = [], set()
    for _, b in boxes.iterrows():
        rc = M.cells_touching_box(b["lat_min"], b["lat_max"],
                                  b["lon_min"], b["lon_max"], res)
        lit_cells |= rc
        rec = {"paper_id": b["paper_id"], "authors": b["authors"], "year": b["year"],
               "region": b["region"], "basin": b["basin"], "cells_total": len(rc)}
        for label, cells in bases:
            inside = rc & cells
            rec[f"in_{label}"] = len(inside)
            rec[f"frac_{label}"] = round(len(inside) / len(rc), 4) if rc else 0.0
        rows.append(rec)
    lit = pd.DataFrame(rows).sort_values("frac_full").reset_index(drop=True)
    csv_path = OUTDIR / f"literature_vs_{tag}.csv"
    lit.to_csv(csv_path, index=False)

    print(f"\n[literature] {len(lit)} regions, both bases ({time.perf_counter() - t2:.1f}s)")
    print(f"{'basis':>6s} {'outside':>8s} {'partial':>8s} {'inside':>7s} "
          f"{'lit cells in':>13s} {'of ' + str(len(lit_cells)):>8s}")
    for label, cells in bases:
        f = lit[f"frac_{label}"]
        n_in = len(lit_cells & cells)
        print(f"{label:>6s} {int((f == 0).sum()):8d} "
              f"{int(((f > 0) & (f < 1)).sum()):8d} {int((f >= 1).sum()):7d} "
              f"{n_in:13,d} {100 * n_in / max(len(lit_cells), 1):7.1f}%")

    moved = lit[lit["in_full"] > lit[f"in_{args.year}"]]
    print(f"\n--- regions the full archive reaches and {args.year} does not ({len(moved)}) ---")
    print(f"{'id':>5s} {'region':40s} {'cells':>6s} {'full':>5s} {str(args.year):>5s}")
    for _, r in moved.iterrows():
        print(f"{str(r['paper_id']):>5s} {str(r['region'])[:40]:40s} "
              f"{r['cells_total']:6d} {r['in_full']:5d} {r[f'in_{args.year}']:5d}")

    print(f"\n--- regions wholly outside the full-archive envelope ({int((lit['in_full'] == 0).sum())}) ---")
    print(f"{'id':>5s} {'region':52s} {'cells':>6s}")
    for _, r in lit[lit["in_full"] == 0].iterrows():
        print(f"{str(r['paper_id']):>5s} {str(r['region'])[:52]:52s} {r['cells_total']:6d}")

    # --- like-for-like reach: both layers against both denominators ---
    # The open-ocean denominator is the headline. The envelope denominator asks how
    # much of the ocean wave mode observes the prior literature had examined. WV
    # against the envelope is about 100% by construction and is printed as an
    # arithmetic check.
    ocean = M.open_ocean_cells(res, OCEAN_SAMPLE_DEG, M.load_open_ocean_exclude())
    reach = {}
    print(f"\n[reach] r{res}, both denominators")
    print(f"{'denominator':>22s} {'cells':>8s} {'literature':>18s} {'WV':>18s}")

    def line(name, denom_cells, key, record=True):
        d = len(denom_cells)
        li = len(lit_cells & denom_cells)
        wi = len(cells_all & denom_cells)
        lp = 100.0 * li / d if d else float("nan")
        wp = 100.0 * wi / d if d else float("nan")
        print(f"{name:>22s} {d:8,d} {li:8,d} ({lp:5.2f}%) {wi:8,d} ({wp:5.2f}%)")
        if not record:
            return
        reach[f"denom_{key}_cells"] = d
        reach[f"lit_reach_{key}_cells"] = li
        reach[f"lit_reach_{key}_pct"] = f"{lp:.4f}"
        # WV against the envelope is 100% by construction, since the envelope is the reach
        # numerator dissolved; it is printed as a check and kept out of the sidecar.

    # Open ocean prints as context but stays out of the sidecar: compute_reach.py is the
    # producer for the two open-ocean reach figures and they are already registered from
    # there. Emitting them here too would put one registry value behind two producers,
    # free to disagree, with the aggregator silently taking whichever it read.
    line("open ocean", ocean, "open_ocean", record=False)
    for label, cells in bases:
        line(f"envelope ({label})", cells & ocean, f"envelope_{label}")

    stats = {
        "focus_year": args.year, "h3_res": res,
        "cells_focus_year": len(cells_year), "cells_full_archive": len(cells_all),
        "cells_missed_by_focus_year": len(only_all),
        "lit_regions_total": len(lit), "lit_cells_total": len(lit_cells),
        "input_clean_sha256": M.sha256_of_gz_content(M.resolve_clean(args.clean)),
        "input_literature_sha256": M.sha256_of(M.resolve_literature(args.literature)),
    }
    for label, cells in bases:
        f = lit[f"frac_{label}"]
        stats[f"envelope_{label}_parts"] = len(getattr(envelopes[label], "geoms",
                                                       [envelopes[label]]))
        stats[f"lit_regions_outside_{label}"] = int((f == 0).sum())
        stats[f"lit_regions_partial_{label}"] = int(((f > 0) & (f < 1)).sum())
        stats[f"lit_regions_inside_{label}"] = int((f >= 1).sum())
        stats[f"lit_cells_in_envelope_{label}"] = len(lit_cells & cells)
    stats.update(reach)

    pb = boxes[boxes["paper_id"].astype(str) == str(BOX_COUNT_PAPER)]
    if pb.empty:
        sys.exit(f"refusing: the workbook holds no box for paper {BOX_COUNT_PAPER}")
    if not arch["human_validated"].any():
        sys.exit("refusing: the clean archive holds no reviewed vignette; its review flags are missing")
    try:
        bc = paper_box_counts(arch["lat"], arch["lon"], arch["human_validated"], arch["human_positive"], pb)
    except ValueError as e:
        sys.exit(f"refusing: paper {BOX_COUNT_PAPER}: {e}")
    print(f"\n[paper {BOX_COUNT_PAPER}] {bc['boxes']} boxes: {bc['vignettes']:,} clean vignettes, "
          f"{bc['reviewed']:,} reviewed, {bc['positives']:,} confirmed positive")
    stats.update({f"paper{BOX_COUNT_PAPER}_{k}": v for k, v in bc.items()})
    side = OUTDIR / f"{tag}.stats.csv"
    with side.open("w") as fh:
        fh.write("metric,value\n")
        for k, v in stats.items():
            fh.write(f"{k},{v}\n")
    print(f"\ncsv      -> {csv_path.relative_to(ROOT)}")
    print(f"sidecar  -> {side.relative_to(ROOT)}  ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
