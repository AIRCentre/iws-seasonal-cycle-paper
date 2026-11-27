#!/usr/bin/env python3
"""
Confirmed-positive hotspot map with a zonal apparent-occurrence profile.

reproduce.sh does not draw this figure; analysis/hotspots/rank_positive_cells.py
imports its wilson_interval.

A single H3 density map of confirmed positives (res 2, log-coloured) with a
narrow panel down its right edge showing apparent occurrence: confirmed
positives per *reviewed* vignette, in 5-deg latitude bands. The profile shares
the map's latitude axis: band centres are projected through the Robinson CRS so
the curve tracks the map row-for-row, and the map box is held to the Robinson
aspect so there is no letterbox to break the alignment.

The denominator is reviewed vignettes. Dividing by all vignettes corrects for
acquisition but not for review, and a vignette cannot become a confirmed
positive without having been reviewed. The numerator is therefore capped by
review coverage while that denominator ignores it. Review is queued by
classifier confidence and its share varies across bands by a factor of about 13,
monotonically towards the equator, which is enough to manufacture a feature: the
southern mid-latitude rise visible on positives per vignette is flat on positives
per reviewed vignette. The rate over reviewed
vignettes is also the Internal Waves Service's operational positive rate,
resolved by latitude.

The profile x-axis is labelled "apparent occurrence" because three things other
than ISW occurrence vary with latitude: SAR detectability (Bragg suppression at
high wind), sea ice at high latitude, and review coverage itself. The
full caveat belongs in the figure caption.

Run:           python plot_hotspots_zonal.py
"""

import argparse
from datetime import datetime, timezone

import cartopy.crs as ccrs
import numpy as np
import pandas as pd
from matplotlib.patches import ConnectionPatch

import _isw_maps as m

POSITIVE_H3_RES = 2
BAND_DEG = 5.0
MIN_BAND_N = 100          # drop bands below this many *reviewed* vignettes; also bounds the
                          # Wilson whisker length so a near-empty band cannot blow out the
                          # shared rate axis. Override with --min-band-n. Was a vignette count
                          # once, where 100 was no floor at all: every band from
                          # 75S to 65N clears it on vignettes, while the 60-65N band holds 16
                          # reviewed. On the reviewed count it drops that band and keeps 55-60N
                          # at 198, which is the job the floor was given.
DPI = 300

VIGNETTE_DIR = m.REPO_ROOT / "figures" / "example_vignettes"
VIGNETTE_INDEX = VIGNETTE_DIR / "vignette_index.csv"

# The exemplar row: two regions the prior literature covers, two it never examined,
# spanning both hemispheres. The southern Indian Ocean case is a weaker image than the
# central Pacific alternative but keeps a southern mid-latitude in the row. Order here
# is immaterial: the row is sorted by projected map x at render time, since longitude
# order is not map order on a projection whose left edge is not 180 deg
# (m.SEAM_LONGITUDE, 19 deg east). Positions and study-box membership come from
# vignette_index.csv, the archive's vignette index (not in the deposit).
VIGNETTE_PANELS = [
    ("s1c-wv1-slc-vv-20260216t133934-20260216t133937-006381-00cd70-015.png",
     "Southern Indian Ocean"),
    ("s1d-wv1-slc-vv-20260718t074537-20260718t074540-003725-006ac8-011.png",
     "North Atlantic"),
    ("s1a-wv2-slc-vv-20230522t211117-20230522t211120-048652-05da02-002.png",
     "Off the Amazon shelf"),
    ("s1a-wv1-slc-vv-20240605t015841-20240605t015844-054181-0696d9-077.png",
     "Pacific cold tongue"),
]


def zonal_apparent_occurrence(arch, band_deg, num_col="human_positive",
                              den_col="human_validated"):
    """numerator / denominator counts per latitude band.

    Returns (centres, rate, den, hit, vig): the rate and its denominator `den` are
    over `den_col`; `vig` is the all-vignette count, carried so the read-out shows
    the denominator's share.
    Bands with no denominator come back as NaN. The small-n floor and the
    Wilson intervals are applied by the caller, so the read-out can still show the
    bands that get dropped.

    Parameterised: the defaults (human_positive, human_validated) give confirmed
    positives per reviewed vignette, and (model_positive, model_classified) gives
    model detections per classified vignette.
    """
    for col in (num_col, den_col):
        if col not in arch.columns:
            raise KeyError(f"{col} is not in the cleaned archive; "
                           f"columns are {sorted(arch.columns)}")
    lat = arch["lat"].to_numpy()
    pos = arch[num_col].fillna(False).to_numpy(dtype=bool)
    val = arch[den_col].fillna(False).to_numpy(dtype=bool)
    edges = np.arange(-90.0, 90.0 + band_deg, band_deg)
    centres = edges[:-1] + band_deg / 2.0
    vig = np.array([int(((lat >= lo) & (lat < hi)).sum())
                    for lo, hi in zip(edges[:-1], edges[1:])])
    den = np.array([int(((lat >= lo) & (lat < hi) & val).sum())
                    for lo, hi in zip(edges[:-1], edges[1:])])
    hit = np.array([int(((lat >= lo) & (lat < hi) & pos).sum())
                    for lo, hi in zip(edges[:-1], edges[1:])])
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(den > 0, 100.0 * hit / den, np.nan)
    return centres, rate, den, hit, vig


def wilson_interval(k, n, z=1.959964):
    """95% Wilson score interval for a binomial proportion, returned as (lo, hi)
    fractions. Wilson rather than Wald: the per-band rates sit near zero and some
    bands have no hits, where Wald collapses to zero width or runs negative. n == 0
    yields NaN, and the bounds are clamped to [0, 1]."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = k / n
        denom = 1.0 + z ** 2 / n
        centre = (p + z ** 2 / (2.0 * n)) / denom
        half = (z / denom) * np.sqrt(p * (1.0 - p) / n + z ** 2 / (4.0 * n ** 2))
        lo = np.clip(centre - half, 0.0, 1.0)
        hi = np.clip(centre + half, 0.0, 1.0)
    lo = np.where(n > 0, lo, np.nan)
    hi = np.where(n > 0, hi, np.nan)
    return lo, hi


def load_vignette_index():
    """The filename -> position table of the archive's vignette index (not in the
    deposit). Panel coordinates come from the archive by esa_id join, so a vignette
    cannot end up captioned with a position it does not have."""
    if not VIGNETTE_INDEX.is_file():
        raise SystemExit(f"vignette index not found: {VIGNETTE_INDEX}\n"
                         f"the vignette index is not in the deposit; pass --no-vignettes.")
    idx = pd.read_csv(VIGNETTE_INDEX).set_index("file")
    missing = [f for f, _ in VIGNETTE_PANELS if f not in idx.index]
    if missing:
        raise SystemExit(f"vignette(s) not in the index: {missing}")
    unmatched = [f for f, _ in VIGNETTE_PANELS if not bool(idx.loc[f, "matched"])]
    if unmatched:
        raise SystemExit(f"vignette(s) with no archive position: {unmatched}")
    return idx


def fmt_position(lat, lon):
    ns = "N" if lat >= 0 else "S"
    ew = "E" if lon >= 0 else "W"
    return f"{abs(lat):.1f}\u00b0{ns} {abs(lon):.1f}\u00b0{ew}"


def add_vignette_row(fig, axM, proj, style, geom, idx):
    """Four exemplar SAR vignettes beneath the map, each joined to its acquisition
    position by a leader line.

    The row shows what a detection looks like, and it carries a second claim: two
    of these sit inside published study regions and two in ocean no study has
    examined. That second claim is read from the index, so it follows changes to
    the literature workbook."""
    x0, y0, side, gap = geom

    # Sort by projected x so the leader lines run parallel instead of crossing.
    # Sorting by longitude does not work: the left edge is m.SEAM_LONGITUDE, not
    # 180 deg. With the map centred at 161 deg W the edge is 19 deg E, so 77.5 deg E
    # (southern Indian Ocean) sits at the far left and 20.7 deg W (North Atlantic) at
    # the far right. Changing CENTRAL_LONGITUDE permutes the letters b-e and the
    # caption with them.
    placed = []
    for fname, label in VIGNETTE_PANELS:
        row = idx.loc[fname]
        lat, lon = float(row["lat"]), float(row["lon"])
        mx, my = proj.transform_point(lon, lat, ccrs.PlateCarree())
        placed.append((mx, my, fname, label, lat, lon, int(row["n_study_boxes"]) > 0))
    placed.sort(key=lambda t: t[0])

    axes = []
    for i, (mx, my, fname, label, lat, lon, studied) in enumerate(placed):
        ax = fig.add_axes([x0 + i * (side + gap), y0, side, side])
        ax.imshow(m.plt.imread(str(VIGNETTE_DIR / fname)), cmap="gray",
                  aspect="equal", interpolation="none")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor(style["panel_label_colour"])
            s.set_linewidth(1.0)
        axes.append(ax)

        # Three lines: at 210 mm the panels are 36 mm wide and 8 pt text no longer
        # fits a region name and its position on one line, nor the study-region note
        # on any. Wrapping is explicit so the break points are stable across re-renders.
        ax.text(0.0, -0.055, label,
                transform=ax.transAxes, fontsize=8,
                color=style["panel_label_colour"], va="top")
        ax.text(0.0, -0.135, fmt_position(lat, lon),
                transform=ax.transAxes, fontsize=8,
                color=style["panel_label_colour"], va="top")
        ax.text(0.0, -0.225,
                "within a published\nstudy region" if studied
                else "no published\nstudy region",
                transform=ax.transAxes, fontsize=8,
                color=style["panel_label_colour"], va="top")
        ax.text(0.02, 0.98, "bcde"[i], transform=ax.transAxes, fontsize=8,
                fontweight="bold", color="white", va="top", ha="left")

        # Leader line from the acquisition position on the map to the panel's top
        # edge, plus a marker at the position so the link is readable even where a
        # line runs across a dense part of the map.
        axM.plot([mx], [my], marker="o", ms=3.5, mfc="none",
                 mec=style["panel_label_colour"], mew=0.9, zorder=6)
        fig.add_artist(ConnectionPatch(
            xyA=(mx, my), coordsA=axM.transData,
            xyB=(0.5, 1.0), coordsB=ax.transAxes,
            color=style["panel_label_colour"], linewidth=1.0,
            alpha=0.55, zorder=1))
    return axes


def break_leader_lines(fig, cax, axM, style):
    """Interrupt the leader lines where they cross the colourbar and panel a's
    caption, so a line reads as passing behind them.

    The lines are figure-level artists and so draw above every axes, which lets
    them run from the map down to the row. Reordering them would bury them under
    the map, so white masks go over the lines at the two crossings and the covered
    elements are lifted back above the masks. The caption belongs to the map axes
    and cannot be raised; it is hidden and redrawn at figure level with the same
    content.

    Both masks are measured from the artists they cover. Masks written down as
    figure fractions hold only at the size they were written for: pinning the
    figure to 210 mm moved the map box and widened the caption relative to the
    canvas, so a fixed mask missed the original and the redrawn copy landed a third
    of an inch to its left, leaving two overlapping strings. Measuring costs one
    extra draw pass and survives any change of figsize or layout.
    """
    from matplotlib.patches import Rectangle
    from matplotlib import text as mtext

    fig.canvas.draw()                      # extents are only real once laid out
    rend = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()

    def mask(bbox, pad=0.006):
        bb = bbox.transformed(to_fig)
        fig.add_artist(Rectangle((bb.x0 - pad, bb.y0 - pad),
                                 bb.width + 2 * pad, bb.height + 2 * pad,
                                 transform=fig.transFigure,
                                 facecolor=style["background_colour"],
                                 edgecolor="none", zorder=1.5))

    # Everything the leader lines cross on their way down from the map: the colourbar
    # block, and every piece of text the map axes draws below itself: cartopy's
    # longitude labels and the H3 caption. They are found by geometry, so no cartopy
    # label API is needed. Any Text belonging to the map axes whose extent lies
    # wholly under the axes is one of them.
    mask(cax.get_tightbbox(rend))          # the bar, its ticks and its label
    cax.set_zorder(2.0)

    ax_bb = axM.get_window_extent(rend)
    for artist in axM.findobj(mtext.Text):
        if not artist.get_text() or not artist.get_visible():
            continue
        try:
            bb = artist.get_window_extent(rend)
        except Exception:
            continue
        if bb.height == 0 or bb.y1 >= ax_bb.y0:
            continue
        mask(bb)
        f = bb.transformed(to_fig)
        artist.set_visible(False)
        # Redrawn by bounding-box corner, so only the original's appearance has to be
        # reproduced.
        fig.text(f.x0, f.y0, artist.get_text(),
                 fontsize=artist.get_fontsize(), color=artist.get_color(),
                 fontstyle=artist.get_fontstyle(), alpha=artist.get_alpha(),
                 ha="left", va="bottom", zorder=2.0)


def build(arch, dpi, out_prefix, min_band_n, with_vignettes=True,
          num_col="human_positive", den_col="human_validated",
          map_noun="confirmed positives",
          profile_xlabel="apparent occurrence\n(positives / reviewed, %)",
          script_name="plot_hotspots_zonal.py"):
    style = m.STYLE
    proj = ccrs.Robinson(central_longitude=m.CENTRAL_LONGITUDE)
    m.use_sans_serif()

    # Map box held to the Robinson aspect (0.775*8.268 / (0.4930*6.60) = 1.969) so it
    # fills its box with no letterbox. The profile aligns to the box, so the box must
    # equal the drawn map. Drawn at print size, 210 mm (8.268 in), the A4 page width,
    # with the vertical stack solved from the bottom up: 0.70 in of
    # exemplar captions, the 1.46 in panels, the colourbar block with its ticks and
    # label, the map's own caption, then the map.
    #
    # Left margin 0.035 (7.4 mm) is set by the widest latitude label, and that is
    # "0 deg" at the equator rather than "60 deg N": Robinson pulls the high-latitude
    # labels inward, so they sit well clear of the canvas edge.
    fig_h = 6.60 if with_vignettes else 4.500
    fig = m.plt.figure(figsize=(8.268, fig_h))
    fig.patch.set_facecolor(style["background_colour"])
    if with_vignettes:
        MAP_Y, MAP_H = 0.4695, 0.4930
        CBAR_Y = 0.3876
        VIG = (0.035, 0.1061, 0.1763, 0.0233)  # x0, y0, side, gap
    else:
        # Map raised and the colourbar dropped: the caption hangs 26 pt below
        # the map axes while the bar sits at an absolute figure fraction, and on this
        # shorter canvas the bar landed on top of the caption. The room came from the top
        # margin, which was 0.55 in against the 0.25 in the profile title needs. MAP_Y
        # moves and MAP_H does not: MAP_H * fig_h is pinned at 3.2535 in by the Robinson
        # aspect lock, so changing it would letterbox the map and break the profile's
        # row-for-row alignment. Bottom stack, in inches: 0.38 caption drop, 0.09 gap,
        # 0.054 bar, 0.42 for its ticks and label. That last figure is measured off a
        # render: estimated at 0.32, it clipped the colourbar's axis label against the
        # canvas edge.
        MAP_Y, MAP_H = 0.206, 0.723
        CBAR_Y = 0.092
        VIG = None
    axM = fig.add_axes([0.035, MAP_Y, 0.775, MAP_H], projection=proj)
    # Profile narrowed and pulled left of a 0.83/0.15 box: the latitude axis on
    # its right-hand edge needs room for the tick labels and the axis label outside
    # the axes, and at a 0.98 right edge they ran off the canvas. 0.04 of margin was
    # too generous and 0.02 too tight; 0.027 clears the labels without stranding the
    # profile against the edge.
    axP = fig.add_axes([0.82, MAP_Y, 0.133, MAP_H])
    cax = fig.add_axes([0.24, CBAR_Y, 0.42, 0.012])

    pos = arch[arch[num_col].fillna(False).astype(bool)].reset_index(drop=True)
    m.setup_panel(axM, style)
    h3 = m.plot_archive_h3(axM, pos, POSITIVE_H3_RES, style, cax=cax,
                           noun=map_noun, show_coverage=False,
                           orientation="horizontal")

    # --- zonal apparent-occurrence profile, aligned to the map's latitude axis ---
    centres, rate, den, hit, vig = zonal_apparent_occurrence(arch, BAND_DEG,
                                                             num_col, den_col)
    lo, hi = wilson_interval(hit, den)     # 95% interval on positives/reviewed, fractions
    band_y = proj.transform_points(
        ccrs.PlateCarree(),
        np.full(centres.shape, float(m.CENTRAL_LONGITUDE)), centres)[:, 1]

    axP.set_ylim(axM.get_ylim())           # share the map's projected-y extent
    good = np.isfinite(rate) & (den >= min_band_n)
    axP.fill_betweenx(band_y[good], 0.0, rate[good],
                      color=style["footprint_validated_colour"], alpha=0.20)
    # Wilson whiskers under the markers so the points stay legible on top.
    err_lo = np.clip(rate[good] - 100.0 * lo[good], 0.0, None)
    err_hi = np.clip(100.0 * hi[good] - rate[good], 0.0, None)
    axP.errorbar(rate[good], band_y[good], xerr=np.vstack([err_lo, err_hi]),
                 fmt="none", ecolor=style["footprint_validated_colour"],
                 elinewidth=1.0, capsize=2.0, capthick=1.0, alpha=0.85, zorder=2)
    axP.plot(rate[good], band_y[good], color=style["footprint_validated_colour"],
             lw=1.3, marker="o", ms=2.5, zorder=3)
    axP.set_xlim(left=0.0)
    # Latitude axis on the right-hand edge. The profile shares the map's projected y,
    # so the ticks are the map's latitudes pushed through the same Robinson transform;
    # a linear axis here would mislabel every band. Right-hand side so it reads with
    # the profile instead of competing with the map's own left-edge labels.
    tick_lats = [-60, -30, 0, 30, 60]
    tick_y = proj.transform_points(
        ccrs.PlateCarree(),
        np.full(len(tick_lats), float(m.CENTRAL_LONGITUDE)),
        np.array(tick_lats, dtype=float))[:, 1]
    axP.yaxis.set_label_position("right")
    axP.yaxis.set_ticks_position("right")
    axP.set_yticks(tick_y)
    axP.set_yticklabels([f"{abs(v)}\u00b0{'N' if v > 0 else 'S' if v < 0 else ''}"
                         for v in tick_lats])
    axP.set_ylabel("Latitude", fontsize=8, color=style["panel_label_colour"])
    axP.spines[["top", "left"]].set_visible(False)
    axP.spines["right"].set_color(style["panel_label_colour"])
    axP.tick_params(labelsize=8, colors=style["panel_label_colour"])
    axP.set_xlabel(profile_xlabel, fontsize=8,
                   color=style["panel_label_colour"])
    axP.set_title("by 5\u00b0 band", fontsize=8, color=style["panel_label_colour"],
                  loc="left", pad=6)

    # Panel letters: the exemplar row makes this a multi-panel figure. The map and its
    # zonal profile share one letter (a), since the profile shares the map's latitude
    # axis.
    if with_vignettes:
        axM.text(0.0, 1.02, "a", transform=axM.transAxes, fontsize=8,
                 fontweight="bold", color=style["title_colour"], va="bottom")
        add_vignette_row(fig, axM, proj, style, VIG, load_vignette_index())
        break_leader_lines(fig, cax, axM, style)

    out = m.FIGURE_OUTPUT_DIR / f"{out_prefix}_{m.run_stamp()}.png"
    m.stamp_and_log(fig, out, dpi, script_name, facecolor=fig.get_facecolor())
    m.plt.close(fig)
    print(f"  saved -> {out.resolve()}  ({out.stat().st_size / 1e6:.1f} MB)")

    # per-band read-out, including the bands the min-n floor drops
    print(f"  [zonal] min_band_n = {min_band_n} {den_col} vignettes; bands below it are dropped")
    print("  [zonal] band_centre  reviewed  vignettes  positives   occ_%      wilson95_%   kept")
    for c, d, v, hh, r, l, u in zip(centres, den, vig, hit, rate, lo, hi):
        kept = bool(np.isfinite(r) and d >= min_band_n)
        rtxt = "     -" if not np.isfinite(r) else f"{r:6.2f}"
        wtxt = "-" if not np.isfinite(l) else f"[{100 * l:5.2f},{100 * u:5.2f}]"
        print(f"    {c:+6.1f}      {d:8d}   {v:8d}   {hh:7d}   {rtxt}   {wtxt:>15}   "
              f"{'yes' if kept else 'drop'}")
    shown = np.isfinite(rate) & (den >= min_band_n)
    xmax = float(np.nanmax(100.0 * hi[shown])) if shown.any() else float("nan")
    print(f"  [zonal] bands shown {int(shown.sum())} / dropped {int((~shown).sum())}; "
          f"rate-axis max (largest Wilson upper) = {xmax:.2f}%")
    return out, h3, (centres, rate, den, hit, vig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clean", default=None,
                    help="Cleaned centroid table (default: canonical data/derived/metadata_clean.csv.gz).")
    ap.add_argument("--dpi", type=int, default=DPI)
    ap.add_argument("--output-prefix", default="isw_hotspots_zonal")
    ap.add_argument("--min-band-n", type=int, default=MIN_BAND_N,
                    help="Drop zonal bands with fewer than this many reviewed vignettes "
                         "(default %(default)s); also bounds the sparse-band whisker.")
    ap.add_argument("--no-vignettes", action="store_true",
                    help="Omit the exemplar vignette row and revert to the map-only layout.")
    args = ap.parse_args()

    clean = m.resolve_clean(args.clean)
    print(f"[input] clean {clean.name}")
    clean_sha = m.sha256_of_gz_content(clean)
    m.ensure_natural_earth()
    arch = m.load_clean_archive(clean)

    out, h3, (centres, rate, den, hit, vig) = build(arch, args.dpi, args.output_prefix,
                                                    args.min_band_n,
                                                    with_vignettes=not args.no_vignettes)

    shown = np.isfinite(rate) & (den >= args.min_band_n)
    rate_shown = rate[shown]
    stats = {
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input_clean": clean.name, "input_clean_sha256": clean_sha,
        "band_deg": BAND_DEG,
        "band_denominator": "reviewed_vignettes",
        "min_band_n": args.min_band_n,
        "wilson_z": 1.959964,
        "n_vignettes": len(arch),
        "n_validated": int(arch["human_validated"].astype(bool).sum()),
        "n_positive": int(arch["human_positive"].astype(bool).sum()),
        "n_bands_shown": int(shown.sum()),
        "n_bands_dropped": int((~shown).sum()),
        "h3_density_res": h3["h3_res"],
        "h3_occupied_cells": h3["occupied_cells"],
        "zonal_occ_max_pct": round(float(rate_shown.max()), 3),
        "zonal_occ_argmax_band": float(centres[shown][int(np.argmax(rate_shown))]),
    }
    m.write_sidecar(m.FIGURE_OUTPUT_DIR / f"{args.output_prefix}.stats.csv", stats)
    print(f"[log] render index appended to {m.OUTPUT_LOG}")


if __name__ == "__main__":
    main()
