#!/usr/bin/env python3
"""
Coverage / step-change figure (two panels, Robinson).
  a  prior literature coverage:     bounding boxes from the workbook
  b  sampling intensity:            equal-area H3 cells (res 2), log-coloured

The prior case-study record against the single-instrument WV field. Every
vignette is classified, so panel b is operational coverage. The footprint-union
area is shown in the footprint figure (plot_validated_positives.py) and reported
in the text, so it is not repeated here. Inputs are the canonical data/ files
unless overridden. Emits a <stem>.stats.csv sidecar. The figure title belongs in
the caption.

Run:           python plot_coverage_stepchange.py
               python plot_coverage_stepchange.py --clean <f.csv.gz> --literature <f.xlsx>
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import cartopy.crs as ccrs

import _isw_maps as m

COVERAGE_H3_RES = 2          # H3 resolution for panel b
DPI = 300


def build(lit, arch, dpi, out_prefix):
    style = m.STYLE
    proj = ccrs.Robinson(central_longitude=m.CENTRAL_LONGITUDE)
    m.use_sans_serif()

    # Drawn at print size: 210 mm (8.268 in), the A4 page width, so
    # 8 pt lettering and the >= 1 pt line floor mean what they say. Height is 9.70 in
    # (246 mm), just inside the ~247 mm cap. At 210 mm wide the map boxes are
    # aspect-locked (Robinson, 1.9694), so the figure cannot be scaled uniformly and
    # the fractions below are solved for this size.
    #
    # The 0.055 left margin (0.45 in) holds the latitude labels: setup_panel writes
    # them outside the map with an 8 pt offset, and "60 deg N" at 8 pt needs about
    # 0.44 in. A 0.02 margin let them run off the canvas.
    MAP_L, MAP_W = 0.055, 0.925
    H = 0.4004
    A_Y, B_Y = 0.5671, 0.11
    # Bar lifted off the foot of the canvas: beneath it sit both the tick labels and
    # the axis title, about 0.35 in of 8 pt text, and at y=0.030 the title
    # ran off the bottom edge. 0.045 leaves 0.44 in. The bottom band is 1.07 in, taken
    # out of the top margin, which only has to clear an 8 pt panel title.
    CBAR = [0.30, 0.045, 0.40, 0.010]

    fig = m.plt.figure(figsize=(8.268, 9.70))
    fig.patch.set_facecolor(style["background_colour"])
    axA = fig.add_axes([MAP_L, A_Y, MAP_W, H], projection=proj)
    axB = fig.add_axes([MAP_L, B_Y, MAP_W, H], projection=proj)

    m.setup_panel(axA, style)
    m.plot_literature_boxes(axA, lit, style)
    axA.set_title("a", fontsize=8, fontweight="bold", color=style["title_colour"],
                  loc="left", pad=10)
    axA.set_title("Prior literature coverage",
                  fontsize=8, fontweight="bold", color=style["title_colour"],
                  loc="center", pad=10)

    m.setup_panel(axB, style)
    cax = fig.add_axes(CBAR)
    h3 = m.plot_archive_h3(axB, arch, COVERAGE_H3_RES, style, cax=cax, show_coverage=False,
                           orientation="horizontal")
    axB.set_title("b", fontsize=8, fontweight="bold", color=style["title_colour"],
                  loc="left", pad=10)
    axB.set_title("Sampling intensity",
                  fontsize=8, fontweight="bold", color=style["title_colour"],
                  loc="center", pad=10)

    out = m.FIGURE_OUTPUT_DIR / f"{out_prefix}_{m.run_stamp()}.png"
    m.stamp_and_log(fig, out, dpi, "plot_coverage_stepchange.py",
                    facecolor=fig.get_facecolor())
    m.plt.close(fig)
    print(f"  saved -> {out.resolve()}  ({out.stat().st_size / 1e6:.1f} MB)")
    return out, h3


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clean", default=None,
                    help="Cleaned centroid table (default: canonical data/derived/metadata_clean.csv.gz).")
    ap.add_argument("--literature", default=None,
                    help="Literature workbook (default: canonical data/ISW_literature_spatial_coverage.xlsx).")
    ap.add_argument("--dpi", type=int, default=DPI)
    ap.add_argument("--output-prefix", default="isw_coverage_stepchange")
    args = ap.parse_args()

    clean = m.resolve_clean(args.clean)
    literature = m.resolve_literature(args.literature)
    print(f"[input] clean      {clean.name}")
    print(f"[input] literature {literature.name}")
    clean_sha = m.sha256_of_gz_content(clean)
    literature_sha = m.sha256_of(literature)

    m.ensure_natural_earth()
    lit = m.load_literature_data(literature)
    arch = m.load_clean_archive(clean)

    out, h3 = build(lit, arch, args.dpi, args.output_prefix)

    stats = {
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input_clean": clean.name, "input_clean_sha256": clean_sha,
        "input_literature": literature.name, "input_literature_sha256": literature_sha,
        "n_vignettes": len(arch),
        "literature_regions": len(lit),
        "literature_papers": int(lit["paper_id"].nunique()),
        "literature_year_min": int(lit["year"].min()),
        "literature_year_max": int(lit["year"].max()),
        "h3_density_res": h3["h3_res"],
        "h3_occupied_cells": h3["occupied_cells"],
        "h3_cell_count_max": h3["cell_count_max"],
    }
    m.write_sidecar(m.FIGURE_OUTPUT_DIR / f"{args.output_prefix}.stats.csv", stats)
    print(f"[log] render index appended to {m.OUTPUT_LOG}")


if __name__ == "__main__":
    main()
