#!/usr/bin/env python3
"""Supplementary figure: statistically elevated cells and the centres they form.

Colours follow the shared map style, with viridis for the sequential fill. Text
is 8 pt in sentence case, at the 210 mm print width.

Draws the per-cell test's result rather than recomputing it. The elevated set and the centres are
read from analysis/hotspots/output/, which rank_positive_cells.py writes.

Four layers, bottom to top: the wave-mode acquisition envelope and the prior study
regions clipped to it, exactly as Fig. 1a draws them; the elevated cells filled by
confirmed detections per reviewed vignette; and a numbered marker at the centroid of
each of the six largest centres, numbered by rank on pooled confirmed positives. The
markers carry no second state: which centres prior work has and has not reached is
readable from the literature boxes underneath, and named in the caption.

Markers rather than dissolved centre outlines: a union of hexagons straddling the
antimeridian has to be cut and rejoined in projected space, and the centres read as
blocks of fill without it.

The fill runs from the global reviewed-set rate rather than from zero, so the colour
reads as distance above the null the test measures against. Nothing drawn can fall
below it: every cell here cleared a one-sided test against that same rate.

The fill is per reviewed vignette because review coverage varies between cells by
more than an order of magnitude, so a fill on the raw rate would partly be a map of
where review has reached. Same denominator as the test itself.

Run:
    python3 figures/python/plot_centres.py
"""

import argparse
import sys
from pathlib import Path

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from matplotlib.patheffects import withStroke

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isw_maps as M  # noqa: E402

HOTSPOTS = M.REPO_ROOT / "analysis" / "hotspots" / "output"
TEST_CSV = HOTSPOTS / "positive_cell_test.csv"
CENTRE_CSV = HOTSPOTS / "positive_centre_rank.csv"
CELL_CSV = HOTSPOTS / "positive_cell_rank.csv"

# 210 mm wide. Height chosen so the Robinson globe plus the longitude labels and the
# colourbar sit inside it without the margins doing any scaling.
FIGSIZE = (8.268, 4.60)
DPI = 300
N_LABELLED = 6


def hex_polys(cells, values):
    """H3 boundaries as PlateCarree polygons, antimeridian cells drawn on both sides.

    Same treatment as _isw_maps.plot_archive_h3: a cell spanning the seam has to be
    emitted twice or it draws as a band across the whole map.
    """
    import h3
    polys, vals, split = [], [], 0
    for cell, v in zip(cells, values):
        b = h3.cell_to_boundary(cell)
        lons = np.array([p[1] for p in b])
        lats = np.array([p[0] for p in b])
        if lons.max() - lons.min() > 180:
            polys.append(np.column_stack([np.where(lons < 0, lons + 360, lons), lats]))
            vals.append(v)
            polys.append(np.column_stack([np.where(lons > 0, lons - 360, lons), lats]))
            vals.append(v)
            split += 1
            continue
        polys.append(np.column_stack([lons, lats]))
        vals.append(v)
    return polys, np.array(vals), split


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--literature", default=None)
    ap.add_argument("--labelled", type=int, default=N_LABELLED)
    args = ap.parse_args()

    for p in (TEST_CSV, CENTRE_CSV, CELL_CSV):
        if not p.is_file():
            sys.exit(f"missing {p.relative_to(M.REPO_ROOT)}; run "
                     f"analysis/hotspots/rank_positive_cells.py first")

    test = pd.read_csv(TEST_CSV)
    cells = pd.read_csv(CELL_CSV)
    centres = pd.read_csv(CENTRE_CSV)

    hot = test[test["elevated"]].merge(
        cells[["cell", "lat", "lon", "n_lit_regions"]], on="cell", how="left")
    if hot.empty:
        sys.exit("no elevated cells in the test output; nothing to draw")
    print(f"[input] {len(hot):,} elevated cells, {len(centres)} centres, "
          f"{int(hot['positives'].sum()):,} positives in the elevated set")

    M.use_sans_serif()
    M.ensure_natural_earth()
    lit = M.load_literature_data(M.resolve_literature(args.literature))

    fig = plt.figure(figsize=FIGSIZE, dpi=DPI,
                     facecolor=M.STYLE["background_colour"])
    ax = fig.add_axes([0.045, 0.10, 0.86, 0.86],
                      projection=ccrs.Robinson(central_longitude=M.CENTRAL_LONGITUDE))
    cax = fig.add_axes([0.915, 0.22, 0.016, 0.56])

    M.setup_panel(ax)
    n_clipped = M.plot_literature_boxes(ax, lit)

    # Per-cell rates. Every statistic below is taken from this rather than from the
    # polygon array hex_polys returns: that one carries a seam-crossing cell twice, so a
    # percentile or a count over it weights those cells double.
    rates = hot["rate_of_validated_pct"].to_numpy()
    polys, vals, split = hex_polys(hot["cell"].tolist(), rates)
    # The ramp runs from the global reviewed-set rate to the 95th percentile of the
    # elevated set. Every cell drawn cleared a one-sided test against that global
    # rate, so nothing here can sit below it, and a ramp anchored at zero would spend
    # its bottom sixth on unreachable colour. Anchored at the null, the fill reads as
    # how far above the rate a cell sits. p0 is recomputed from the test family so it
    # is the same number the binomial used.
    p0_pct = 100.0 * test["positives"].sum() / test["validated"].sum()
    vmax = float(np.percentile(rates, 95))
    pc = PolyCollection(polys, array=vals, cmap=M.STYLE["density_cmap"],
                        clim=(p0_pct, vmax),
                        transform=ccrs.PlateCarree(), edgecolors="none",
                        linewidths=0, zorder=4)
    ax.add_collection(pc)
    cbar = fig.colorbar(pc, cax=cax, extend="max")
    cbar.set_label("Confirmed detections per reviewed vignette (%)", fontsize=8,
                   color=M.STYLE["panel_label_colour"])
    cbar.ax.tick_params(labelsize=8, colors=M.STYLE["panel_label_colour"])
    over = int((rates > vmax).sum())
    print(f"[cells] fill spans {rates.min():.1f}% to {rates.max():.1f}%; ramp "
          f"{p0_pct:.2f}% (the global rate) to {vmax:.1f}% (p95), "
          f"{over} cells above it; {split} cells split at the antimeridian")

    # Uniform white markers. Filling the marker black where the centre intersects no
    # published study region spent a visual channel on one bit (only centre 1 of the
    # labelled six) and lost the disc against the dark end of the viridis ramp. Novelty
    # is already on the map: a centre with no reddish-purple box over it is untouched
    # by prior work, and the caption names those centres.
    top = centres.head(args.labelled)
    for _, r in top.iterrows():
        ax.plot(r["centroid_lon"], r["centroid_lat"], marker="o", markersize=9,
                markerfacecolor="#ffffff", markeredgecolor="#000000",
                markeredgewidth=1.0, transform=ccrs.PlateCarree(), zorder=6,
                linestyle="none")
        ax.annotate(str(int(r["rank"])),
                    xy=(r["centroid_lon"], r["centroid_lat"]),
                    xycoords=ccrs.PlateCarree()._as_mpl_transform(ax),
                    ha="center", va="center", fontsize=8, zorder=7, color="#000000",
                    path_effects=[withStroke(linewidth=1.0, foreground="#ffffff")])
    novel_labelled = top[top["n_lit_regions"] == 0]
    print(f"[markers] ranked by pooled confirmed positives; "
          f"{len(novel_labelled)} of the {len(top)} labelled centres intersect no "
          f"published study region "
          f"({', '.join(str(int(v)) for v in novel_labelled['rank'])})")

    stamp = M.run_stamp()
    out = M.FIGURE_OUTPUT_DIR / f"isw_centres_{stamp}.png"
    M.stamp_and_log(fig, out, DPI, Path(__file__).name,
                    facecolor=M.STYLE["background_colour"])
    print(f"  saved -> {out}")

    novel_centres = centres[centres["n_lit_regions"] == 0]
    top_share = 100.0 * top["positives"].sum() / cells["positives"].sum()
    M.write_sidecar(M.FIGURE_OUTPUT_DIR / "isw_centres.stats.csv", {
        "elevated_cells": len(hot),
        "elevated_positives": int(hot["positives"].sum()),
        "centres": len(centres),
        "centres_multicell": int((centres["n_cells"] > 1).sum()),
        "centres_no_literature": len(novel_centres),
        "positives_in_centres_no_literature": int(novel_centres["positives"].sum()),
        "labelled_centres": len(top),
        "labelled_share_of_all_positives_pct": round(top_share, 2),
        "literature_regions_clipped_out": n_clipped if n_clipped is not None else "",
        "fill_min_pct": round(float(rates.min()), 2),
        "fill_max_pct": round(float(rates.max()), 2),
        "fill_ramp_min_pct": round(p0_pct, 3),
        "fill_ramp_max_pct": round(vmax, 2),
        "cells_above_ramp": over,
        "cells_split_at_antimeridian": split,
    })
    print(f"[caption] the {len(top)} labelled centres hold {top_share:.1f}% of all "
          f"confirmed detections")
    plt.close(fig)


if __name__ == "__main__":
    main()
