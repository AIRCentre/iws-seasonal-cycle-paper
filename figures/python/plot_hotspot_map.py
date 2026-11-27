#!/usr/bin/env python3
"""Fig. 3a, the hotspot map, and Fig. 3 itself, the map stacked over the hotspot cycles.

  a     every hotspot from centers.py, drawn as its H3 resolution-2 cells (centers/cells.csv, column
        center_annual_mean_corrected), filled blue (#0072B2, Okabe-Ito), on gray land; no occurrence field.
        Each hotspot is labeled with its number, which is its rank by confirmed positives
        (centers/centers_annual_mean_corrected.csv; centers.py sorts by positives). A label sits beside its
        hotspot's positive-weighted centroid; where two labels would overlap (7 and 13, 10 and 16) they are
        moved apart and joined to their centroids by leader lines.
  b-m   the hotspot cycles page, drawn in Julia by seasonal_figures.jl (panels lettered from b).

Projection, central meridian and seam are _isw_maps.py's (Robinson, CENTRAL_LONGITUDE = -161, seam at 19 E), as
Fig. 2's; the map axes are Fig. 2's width, 0.775 of 210 mm = 162.8 mm, held to the Robinson aspect. The map page
and the cycles page are stacked into one vector PDF, 210 mm wide, fonts embedded, by pypdf; the PNG is stacked the
same way from the two 300 dpi PNGs. The stacked page's height goes to the sidecar; above MAX_HEIGHT_MM the
script stops, since Fig. 3 then has to fall back to fewer cycle panels (seasonal_figures.jl, MAIN_PANELS).

Reads only stage outputs; computes no rate. Writes into the run folder (figures/seasonal_hotspot_map.{png,pdf},
figures/seasonal_hotspots.{png,pdf,stats.csv}); reproduce.sh runs it on the run folder it
creates.

    python figures/python/plot_hotspot_map.py --selftest
    python figures/python/plot_hotspot_map.py --run-dir runs/<stamp>_reproduce
"""

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "analysis" / "seasonal"))
import common as c  # noqa: E402

MAP_NAME = "seasonal_hotspot_map"
NAME = "seasonal_hotspots"
CYCLES = "seasonal_center_annual_mean_corrected"
FILL = "#0072B2"
DPI = 300
PAGE_W_IN = 8.268                 # 210 mm
MAP_W = 0.775                     # of the page width, as Fig. 2's map axes
MAP_H_IN = 0.4930 * 6.60          # Fig. 2's map box height, which the Robinson outline fills
TOP_IN, BOTTOM_IN = 0.20, 0.24    # room for the panel letter above and the longitude labels below
MAX_HEIGHT_MM = 247.0             # the page height limit
PT_PER_MM = 72 / 25.4
# Label offsets from the centroid, in points (dx, dy). Every label sits up and to the right of its centroid by
# default; the pairs whose labels would collide are pulled apart, with a leader line back to the centroid.
DEFAULT_OFFSET = (3.0, 3.0)
LEADER_OFFSETS = {7: (-14.0, -9.0), 13: (12.0, -9.0), 10: (12.0, 9.0), 16: (-14.0, -10.0)}
# Labels moved to the other side of their hotspot, close enough to need no leader: 14 sits west of 17 and their
# labels touched when both sat to the right (found by the overlap check below).
SIDE_OFFSETS = {14: (-3.0, 3.0)}
# Hotspot 21 sits at 30.9 S, 16.1 E, 3 degrees inside the 19 E seam: the check that it draws whole.
SEAM_CHECK = 21


def hotspot_cells(cells, centers):
    """The hotspot cells as (cell, hotspot number), checked against the centers table: every hotspot has cells,
    its cell count is the table's, and the numbers are the rank by confirmed positives."""
    col = "center_annual_mean_corrected"
    if col not in cells.columns:
        raise ValueError(f"cells.csv has no {col}")
    h = cells[cells[col].notna()][["cell", col]].rename(columns={col: "hotspot"}).copy()
    h["hotspot"] = h["hotspot"].astype(float).astype(int)
    t = centers.copy()
    t["hotspot"] = t["center"].astype(float).astype(int)
    n = h.groupby("hotspot").size()
    if set(n.index) != set(t["hotspot"]):
        raise ValueError("cells.csv and the centers table name different hotspots")
    bad = [int(k) for k, m in zip(t["hotspot"], t["n_cells"]) if n[k] != m]
    if bad:
        raise ValueError(f"cell counts differ from the centers table for hotspots {bad}")
    ranked = t.sort_values(["positives", "hotspot"], ascending=[False, True])["hotspot"].tolist()
    if ranked != sorted(t["hotspot"]):
        raise ValueError("hotspot numbers are not the rank by confirmed positives")
    return h.reset_index(drop=True), t.set_index("hotspot")


def offset_of(k):
    return LEADER_OFFSETS.get(k, SIDE_OFFSETS.get(k, DEFAULT_OFFSET))


def boxes_overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def selftest():
    fails = []

    def check(name, got, want):
        ok = got == want
        print(f"  {name}: {'PASS' if ok else 'FAIL'}" + ("" if ok else f" (got {got}, want {want})"))
        if not ok:
            fails.append(name)

    cells = pd.DataFrame({"cell": list("abcde"), "center_annual_mean_corrected": [1.0, 1.0, 2.0, np.nan, 3.0]})
    centers = pd.DataFrame({"center": [1.0, 2.0, 3.0], "n_cells": [2, 1, 1], "positives": [30, 20, 20]})
    h, t = hotspot_cells(cells, centers)
    check("hotspot cells", list(zip(h["cell"], h["hotspot"])), [("a", 1), ("b", 1), ("c", 2), ("e", 3)])
    for name, cen in (("a count that differs is refused", centers.assign(n_cells=[2, 2, 1])),
                      ("numbers out of rank are refused", centers.assign(positives=[10, 20, 5])),
                      ("a hotspot without cells is refused",
                       pd.concat([centers, pd.DataFrame({"center": [4.0], "n_cells": [1], "positives": [1]})]))):
        try:
            hotspot_cells(cells, cen)
            check(name, False, True)
        except ValueError:
            check(name, True, True)
    check("default offset", offset_of(1), DEFAULT_OFFSET)
    check("leader offset", offset_of(13), LEADER_OFFSETS[13])
    check("side offset", offset_of(14), SIDE_OFFSETS[14])
    check("boxes overlap", (boxes_overlap((0, 0, 2, 2), (1, 1, 3, 3)), boxes_overlap((0, 0, 1, 1), (1, 0, 2, 1))),
          (True, False))
    print(f"=== {'all passed' if not fails else str(len(fails)) + ' failed: ' + ', '.join(fails)} ===")
    return not fails


def draw_map(h, t, out_dir):
    # the map stack is imported here so the self-test runs without cartopy's start-up cost
    import cartopy.crs as ccrs
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.patheffects import withStroke
    from shapely.geometry import Polygon
    import h3
    import _isw_maps as M
    from plot_centres import hex_polys

    style = M.STYLE
    M.use_sans_serif()
    M.ensure_natural_earth()
    proj = ccrs.Robinson(central_longitude=M.CENTRAL_LONGITUDE)
    fig_h = TOP_IN + MAP_H_IN + BOTTOM_IN
    fig = plt.figure(figsize=(PAGE_W_IN, fig_h))
    fig.patch.set_facecolor(style["background_colour"])
    ax = fig.add_axes([(1 - MAP_W) / 2, BOTTOM_IN / fig_h, MAP_W, MAP_H_IN / fig_h], projection=proj)
    M.setup_panel(ax, style)
    polys, _, split = hex_polys(h["cell"].tolist(), np.zeros(len(h)))
    ax.add_collection(PolyCollection(polys, facecolors=FILL, edgecolors="none", linewidths=0,
                                     transform=ccrs.PlateCarree(), zorder=3))
    to_ax = ccrs.PlateCarree()._as_mpl_transform(ax)
    halo = [withStroke(linewidth=2.0, foreground="white")]
    labels = {}
    for k, r in t.sort_index().iterrows():
        dx, dy = offset_of(k)
        lead = k in LEADER_OFFSETS
        kw = dict(arrowprops=dict(arrowstyle="-", color="black", lw=1.0, shrinkA=0, shrinkB=0)) if lead else {}
        labels[k] = ax.annotate(str(k), xy=(r["centroid_lon"], r["centroid_lat"]), xycoords=to_ax,
                                xytext=(dx, dy), textcoords="offset points",
                                ha="left" if dx >= 0 else "right", va="bottom" if dy >= 0 else "top",
                                fontsize=8, color="black", path_effects=halo, zorder=6, annotation_clip=False, **kw)
    ax.text(0.0, 1.02, "a", transform=ax.transAxes, fontsize=8, fontweight="bold", color=style["title_colour"],
            va="bottom")

    # checks on the drawn map: no two labels overlap; the seam hotspot projects as one piece of hexagon size
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    ext = {k: a.get_window_extent(rend) for k, a in labels.items()}
    clashes = [(a, b) for a in ext for b in ext if a < b and
               boxes_overlap((ext[a].x0, ext[a].y0, ext[a].x1, ext[a].y1), (ext[b].x0, ext[b].y0, ext[b].x1, ext[b].y1))]
    seam_cells = h[h["hotspot"] == SEAM_CHECK]["cell"].tolist()
    pieces, width_km = 0, 0.0
    for cell in seam_cells:
        ring = [(lon, lat) for lat, lon in h3.cell_to_boundary(cell)]
        g = proj.project_geometry(Polygon(ring), ccrs.PlateCarree())
        parts = list(getattr(g, "geoms", [g]))
        pieces += len(parts)
        width_km = max(width_km, (g.bounds[2] - g.bounds[0]) / 1000.0)
    lon_span = max(lon for cell in seam_cells for lat, lon in h3.cell_to_boundary(cell))

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{MAP_NAME}.png", dpi=DPI, facecolor=fig.get_facecolor())
    # no creation date, so a rebuild writes the same bytes
    fig.savefig(out_dir / f"{MAP_NAME}.pdf", dpi=DPI, facecolor=fig.get_facecolor(), metadata={"CreationDate": None})
    ax_mm = ax.get_window_extent(rend).width / fig.dpi * 25.4
    plt.close(fig)
    return {"hotspots": len(t), "cells": len(h), "cells_split_at_antimeridian": split,
            "map_axes_width_mm": f"{ax_mm:.1f}", "label_clashes": len(clashes),
            "label_clash_pairs": ";".join(f"{a}-{b}" for a, b in clashes) or "none",
            "leader_lines": ";".join(str(k) for k in sorted(LEADER_OFFSETS)),
            f"hotspot_{SEAM_CHECK}_cells": len(seam_cells), f"hotspot_{SEAM_CHECK}_projected_pieces": pieces,
            f"hotspot_{SEAM_CHECK}_projected_width_km": f"{width_km:.0f}",
            f"hotspot_{SEAM_CHECK}_max_lon": f"{lon_span:.2f}", "seam_longitude": M.SEAM_LONGITUDE}


def stack(out_dir):
    """The map page over the cycles page: one PDF and one PNG. Returns the page size in mm."""
    from pypdf import PdfReader, PdfWriter, Transformation
    from PIL import Image

    top = PdfReader(out_dir / f"{MAP_NAME}.pdf").pages[0]
    bot = PdfReader(out_dir / f"{CYCLES}.pdf").pages[0]
    wt, ht = float(top.mediabox.width), float(top.mediabox.height)
    wb, hb = float(bot.mediabox.width), float(bot.mediabox.height)
    w, hh = max(wt, wb), ht + hb
    wr = PdfWriter()
    page = wr.add_blank_page(width=w, height=hh)
    page.merge_transformed_page(bot, Transformation().translate((w - wb) / 2, 0))
    page.merge_transformed_page(top, Transformation().translate((w - wt) / 2, hb))
    wr.add_metadata({"/Title": NAME, "/Creator": "figures/python/plot_hotspot_map.py"})
    with open(out_dir / f"{NAME}.pdf", "wb") as f:
        wr.write(f)
    a, b = Image.open(out_dir / f"{MAP_NAME}.png").convert("RGB"), Image.open(out_dir / f"{CYCLES}.png").convert("RGB")
    W = max(a.width, b.width)
    im = Image.new("RGB", (W, a.height + b.height), "white")
    im.paste(a, ((W - a.width) // 2, 0))
    im.paste(b, ((W - b.width) // 2, a.height))
    im.save(out_dir / f"{NAME}.png", dpi=(DPI, DPI))
    return w / PT_PER_MM, hh / PT_PER_MM, ht / PT_PER_MM, hb / PT_PER_MM


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run-dir", type=Path)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.run_dir is None:
        sys.exit("refusing: --run-dir is required")
    cells_path = a.run_dir / "centers" / "cells.csv"
    centers_path = a.run_dir / "centers" / "centers_annual_mean_corrected.csv"
    out = a.run_dir / "figures"
    cycles_pdf = out / f"{CYCLES}.pdf"
    c.require(cells_path, centers_path, cycles_pdf, out / f"{CYCLES}.png")
    t0, tick = c.utc_now(), time.time()
    h, t = hotspot_cells(pd.read_csv(cells_path), pd.read_csv(centers_path))
    print(f"[input] {len(t)} hotspots, {len(h)} cells")
    stats = draw_map(h, t, out)
    w, hh, hm, hc = stack(out)
    stats.update({"page_width_mm": f"{w:.1f}", "page_height_mm": f"{hh:.1f}", "map_page_height_mm": f"{hm:.1f}",
                  "cycles_page_height_mm": f"{hc:.1f}", "max_height_mm": MAX_HEIGHT_MM})
    c.write_provenance(out / f"{NAME}.stats.csv", {"cells": cells_path, "centers": centers_path,
                                                   "cycles_pdf": cycles_pdf}, stats, t0)
    for k, v in stats.items():
        print(f"  {k}: {v}")
    if stats["label_clashes"]:
        sys.exit(f"refusing: labels overlap ({stats['label_clash_pairs']}); move them in LEADER_OFFSETS")
    if stats[f"hotspot_{SEAM_CHECK}_projected_pieces"] != stats[f"hotspot_{SEAM_CHECK}_cells"]:
        sys.exit(f"refusing: hotspot {SEAM_CHECK} is split by the seam")
    if hh > MAX_HEIGHT_MM:
        sys.exit(f"refusing: the stacked page is {hh:.1f} mm high, above {MAX_HEIGHT_MM:.0f} mm; draw fewer "
                 f"cycle panels (seasonal_figures.jl, MAIN_PANELS)")
    print(f"  wrote {MAP_NAME}.png, .pdf and {NAME}.png, .pdf, .stats.csv in {out}")
    print(f"=== done, {time.time() - tick:.0f}s ===")


if __name__ == "__main__":
    main()
