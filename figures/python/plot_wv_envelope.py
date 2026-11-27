#!/usr/bin/env python3
"""Supplementary figure: the empirical Sentinel-1 wave-mode coverage envelope.

Draws, on a single Robinson panel, the envelope built by
analysis/wv_scope/build_envelope.py: the dissolved, land-clipped union of the H3
r2 cells the vignette footprints occupy across the whole archive. The prior
literature's study regions are overlaid so the intersection the comparison rests
on can be seen.

This is the evidence for the paper's statement that wave mode observes the open
ocean. It is a neighbourhood envelope at the r2 grain. Supplementary Fig. 1
shows the imaged area.

Run:           python plot_wv_envelope.py
"""

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import cartopy.crs as ccrs

import _isw_maps as m

SCRIPT = Path(__file__).name
DPI = 300
FIGSIZE = (8.268, 4.443)     # print size: 210 mm, the A4 page width
H3_RES = 2


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--envelope", default=None,
                    help="envelope GeoJSON (default: the canonical full-archive r2 file)")
    ap.add_argument("--literature", default=None)
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    m.ensure_natural_earth()
    m.use_sans_serif()

    env_path = Path(args.envelope) if args.envelope else m.WV_ENVELOPE_GEOJSON
    envelope = m.load_wv_envelope(env_path)
    lit_path = m.resolve_literature(args.literature)
    boxes = m.load_literature_data(lit_path)
    print(f"[input] envelope   {env_path.name}")
    print(f"[input] literature {lit_path.name}")

    proj = ccrs.Robinson(central_longitude=m.CENTRAL_LONGITUDE)
    fig = plt.figure(figsize=FIGSIZE, facecolor=m.STYLE["background_colour"])
    # Box solved to the Robinson aspect (1.969), so the map fills it: a Robinson map fits by
    # height, and a box of another aspect leaves dead white at its sides. The
    # 0.055 left margin carries setup_panel's latitude labels; the 0.02 on the right is
    # true margin. With the legend below the map the top margin holds nothing, so
    # it is 0.10 in; the 0.46 in beneath carries the longitude labels, the legend and the
    # study-region line, which sit side by side.
    ax = fig.add_axes([0.055, 0.1035, 0.925, 0.8739], projection=proj)
    m.setup_panel(ax)

    src = ccrs.PlateCarree()
    ax.add_geometries([m.envelope_display_geometry(envelope)], crs=src,
                      facecolor=m.STYLE["envelope_facecolour"], alpha=0.30,
                      edgecolor="none", zorder=3)

    # Literature drawn unfilled here: this panel shows where the prior record sits
    # relative to the envelope, so the parts outside have to stay visible. Outlines
    # are clipped to the ocean, so only land is removed.
    inside = outside = 0
    outlines = []
    for _, row in boxes.iterrows():
        g = m.clip_box_to_envelope(row["lat_min"], row["lat_max"],
                                   row["lon_min"], row["lon_max"], envelope)
        if g.is_empty:
            outside += 1
        else:
            inside += 1
        sea = m.clip_box_to_ocean(row["lat_min"], row["lat_max"],
                                  row["lon_min"], row["lon_max"])
        if not sea.is_empty:
            outlines.append(sea)
    if outlines:
        ax.add_geometries(outlines, crs=src, facecolor="none",
                          edgecolor=m.STYLE["lit_box_edgecolour"],
                          linewidth=m.STYLE["lit_box_linewidth"], zorder=4)
    print(f"  [literature] {inside} regions intersect the envelope, {outside} do not")

    proxies = [
        mpatches.Patch(facecolor=m.STYLE["envelope_facecolour"], alpha=0.30,
                       edgecolor="none", label="WV coverage envelope"),
        mpatches.Patch(facecolor="none", edgecolor=m.STYLE["lit_box_edgecolour"],
                       linewidth=m.STYLE["lit_box_linewidth"],
                       label="Published study area"),
    ]
    # Below the map and hard right. It does not need to clear the longitude labels
    # vertically: they end at about 74% of the width and the legend starts at 79%, so it
    # sits beside them.
    leg = ax.legend(handles=proxies, loc="upper right", frameon=True, fontsize=8,
                    facecolor="white", edgecolor="#cccccc", framealpha=0.8,
                    bbox_to_anchor=(1.0, -0.005))
    for txt in leg.get_texts():
        txt.set_color(m.STYLE["panel_label_colour"])

    outdir = Path(args.outdir) if args.outdir else m.FIGURE_OUTPUT_DIR
    outdir.mkdir(parents=True, exist_ok=True)
    stem = f"isw_wv_envelope_{m.run_stamp()}"
    out_png = outdir / f"{stem}.png"
    m.stamp_and_log(fig, out_png, DPI, SCRIPT,
                    facecolor=m.STYLE["background_colour"], bbox_inches=None)
    plt.close(fig)
    print(f"  saved -> {out_png}  ({out_png.stat().st_size / 1e6:.1f} MB)")

    m.write_sidecar(outdir / "isw_wv_envelope.stats.csv", {
        "h3_res": H3_RES,
        "lit_regions_total": len(boxes),
        "lit_regions_intersecting_envelope": inside,
        "lit_regions_outside_envelope": outside,
        "input_envelope": env_path.name,
        "input_envelope_sha256": m.sha256_of(env_path),
        "input_literature_sha256": m.sha256_of(lit_path),
    })
    print(f"  elapsed {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
