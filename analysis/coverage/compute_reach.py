#!/usr/bin/env python3
"""Observational reach for both layers, at H3 r2 and r3, against the open-ocean
denominator (reach = extent -> cells, both layers).

WV reach   = 20 km vignette footprints (over the cleaned ocean centroids) -> cells,
             intersected with the open-ocean denominator.
Literature reach = study-region boxes -> cells, intersected with the denominator.

Also emits open_ocean_area_km2 (cos-weighted grid area of the open ocean), the
single area denominator build_paper_values.jl uses for the imaged-area percentages.

Emits a metric,value sidecar carrying the SHA-256 of every input it consumed, so
build_paper_values.jl can audit-gate it like the other producers.

Also reports two internal consistency numbers: how many WV cells (and positive-detection
cells) fall outside the open-ocean denominator. The exclusion list assumes WV hardly samples
the excluded seas, so these should be about 0 apart from coastline edge effects; a
concentrated count would mean a sea was wrongly excluded.

Run:
    python3 analysis/coverage/compute_reach.py
"""

import sys
import time
from pathlib import Path


def find_root(start):
    for c in [start] + list(start.parents):
        if (c / "paths.sh").exists():
            return c
    sys.exit("repo root not found (no paths.sh above this script)")


ROOT = find_root(Path(__file__).resolve().parent)
sys.path.insert(0, str(ROOT / "figures" / "python"))
import _isw_maps as M  # noqa: E402
import h3              # noqa: E402

FOOTPRINT_KM = 20.0          # nominal WV footprint side; matches the figures
OCEAN_SAMPLE_DEG = 0.25      # denominator grid step; matches _h3_ocean_cells usage
OUTDIR = ROOT / "analysis" / "coverage" / "output"
SIDECAR = OUTDIR / "reach_summary.csv"


def main():
    t0 = time.perf_counter()
    clean_path = M.resolve_clean(None)
    lit_path = M.resolve_literature(None)
    arch = M.load_clean_archive(clean_path)
    boxes = M.load_literature_data(lit_path)
    exclude = M.load_open_ocean_exclude()

    lat = arch["lat"].to_numpy()
    lon = arch["lon"].to_numpy()
    pos = arch["human_positive"].to_numpy()

    stats = {}
    for res in (2, 3):
        ocean = M.open_ocean_cells(res, OCEAN_SAMPLE_DEG, exclude)
        wv_occ = M.footprint_cells(lat, lon, FOOTPRINT_KM, res)
        lit_occ = M.box_cells(boxes, res)
        rs_wv = M.h3_reach_stats(wv_occ, res, ocean)
        rs_lit = M.h3_reach_stats(lit_occ, res, ocean)
        outside = wv_occ - ocean

        stats[f"iws_reach_h3_r{res}_pct"] = f"{rs_wv['reach_pct']:.4f}"
        stats[f"iws_reach_h3_r{res}_cells_touched"] = rs_wv["ocean_cells_touched"]
        stats[f"iws_reach_h3_r{res}_ocean_cells_total"] = rs_wv["ocean_cells_total"]
        stats[f"lit_reach_h3_r{res}_pct"] = f"{rs_lit['reach_pct']:.4f}"
        stats[f"lit_reach_h3_r{res}_cells_touched"] = rs_lit["ocean_cells_touched"]
        stats[f"wv_cells_outside_denom_r{res}"] = len(outside)

        print(f"  r{res}: denom={rs_wv['ocean_cells_total']:,}  "
              f"WV reach={rs_wv['reach_pct']:.2f}% ({rs_wv['ocean_cells_touched']:,})  "
              f"lit reach={rs_lit['reach_pct']:.2f}% ({rs_lit['ocean_cells_touched']:,})  "
              f"WV-outside={len(outside):,}")

        if res == 2:
            pos_occ = M.footprint_cells(lat[pos], lon[pos], FOOTPRINT_KM, res)
            stats["wv_positive_cells_outside_denom_r2"] = len(pos_occ - ocean)
            oos = []
            for _, b in boxes.iterrows():
                rc = M.cells_touching_box(b["lat_min"], b["lat_max"],
                                          b["lon_min"], b["lon_max"], res)
                if not (rc & ocean):
                    oos.append((b["paper_id"], b.get("region")))
            stats["lit_regions_out_of_scope"] = len(oos)
            ex = [tuple(round(v, 2) for v in h3.cell_to_latlng(c)) for c in list(outside)[:8]]
            print(f"  consistency: WV-outside example (lat,lon) {ex}")
            print(f"  consistency: positive cells outside denom = {len(pos_occ - ocean)}")
            if oos:
                print(f"  disclosure: {len(oos)} literature region(s) out of scope: {oos}")

    stats["open_ocean_area_km2"] = f"{M.open_ocean_area_km2(OCEAN_SAMPLE_DEG, exclude):.1f}"
    stats["input_clean_sha256"] = M.sha256_of_gz_content(clean_path)
    stats["input_literature_sha256"] = M.sha256_of(lit_path)
    stats["input_world_seas_sha256"] = M.sha256_of(M.WORLD_SEAS_SHP)
    stats["input_exclude_sha256"] = M.sha256_of(M.OPEN_OCEAN_EXCLUDE)
    stats["footprint_km"] = f"{FOOTPRINT_KM:g}"
    stats["ocean_sample_deg"] = f"{OCEAN_SAMPLE_DEG:g}"
    stats["n_excluded_polygons"] = len(exclude)

    OUTDIR.mkdir(parents=True, exist_ok=True)
    with SIDECAR.open("w") as f:
        f.write("metric,value\n")
        for k, v in stats.items():
            f.write(f"{k},{v}\n")
    print(f"\n  open-ocean area = {float(stats['open_ocean_area_km2']):,.0f} km2")
    print(f"  sidecar -> {SIDECAR.relative_to(ROOT)}  ({len(stats)} metrics, "
          f"{time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
