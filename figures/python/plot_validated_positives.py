#!/usr/bin/env python3
"""
WV archive footprint with confirmed-positive detections (single landscape panel).

The supplementary footprint figure: every WV vignette drawn as its nominal 20 km
footprint (light blue) with the human-confirmed-positive subset (verdict
verified_positive) overlaid in red, on one large Robinson panel.

This is also the producer of the footprint-area numbers: the sensed-area union
(footprint_union_km2) is written to the <stem>.stats.csv sidecar, which the
Julia values aggregator reads for iws_footprint_union_km2 / iws_footprint_pct_ocean.

Single input: the cleaned centroid table (ocean-only, antimeridian resolved),
which carries the human_validated and human_positive flags.

Robinson projection, sans-serif, white background,
light ocean; confirmed positives in the shared detection red.

Run:           python plot_validated_positives.py
"""

import argparse
from datetime import datetime, timezone

import cartopy.crs as ccrs

import _isw_maps as m

FOOTPRINT_KM = 20.0
FOOTPRINT_FILL_RES = 7
DPI = 300


def build(arch, dpi, out_prefix):
    style = m.STYLE
    proj = ccrs.Robinson(central_longitude=m.CENTRAL_LONGITUDE)
    m.use_sans_serif()

    # One large landscape Robinson panel. Drawn at print size: 210 mm (8.268 in)
    # the A4 page width. The legend sits below the map rather than over
    # it, so the top margin holds nothing and is 0.10 in; the 0.46 in beneath carries
    # the longitude labels and the legend on the right.
    fig = m.plt.figure(figsize=(8.268, 4.419))
    fig.patch.set_facecolor(style["background_colour"])
    axM = fig.add_axes([0.02, 0.1041, 0.96, 0.8733], projection=proj)

    m.setup_panel(axM, style)
    cov = m.plot_archive_footprint(axM, arch, FOOTPRINT_KM, FOOTPRINT_FILL_RES,
                                   style, show_positives=True, show_coverage=False)

    out = m.FIGURE_OUTPUT_DIR / f"{out_prefix}_{m.run_stamp()}.png"
    m.stamp_and_log(fig, out, dpi, "plot_validated_positives.py",
                    facecolor=fig.get_facecolor())
    m.plt.close(fig)
    print(f"  saved -> {out.resolve()}  ({out.stat().st_size / 1e6:.1f} MB)")
    return out, cov


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clean", default=None,
                    help="Cleaned centroid table (default: canonical data/derived/metadata_clean.csv.gz).")
    ap.add_argument("--dpi", type=int, default=DPI)
    ap.add_argument("--output-prefix", default="isw_validated_positives")
    args = ap.parse_args()

    clean = m.resolve_clean(args.clean)
    print(f"[input] clean {clean.name}")
    clean_sha = m.sha256_of_gz_content(clean)

    m.ensure_natural_earth()
    arch = m.load_clean_archive(clean)
    n_validated = int(arch["human_validated"].sum())

    out, cov = build(arch, args.dpi, args.output_prefix)

    stats = {
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input_clean": clean.name, "input_clean_sha256": clean_sha,
        "n_vignettes": len(arch),
        "n_validated": n_validated,
        "n_positive": cov["n_positive"],
        "footprint_km": FOOTPRINT_KM,
        "footprint_union_km2": cov["union_km2"],
        "footprint_fill_res": cov["fill_res"],
        "footprint_n_cells": cov["n_cells"],
    }
    m.write_sidecar(m.FIGURE_OUTPUT_DIR / f"{args.output_prefix}.stats.csv", stats)
    print(f"[log] render index appended to {m.OUTPUT_LOG}")


if __name__ == "__main__":
    main()
