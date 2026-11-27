#!/usr/bin/env python3
"""WV acquisition-geometry figure: spacing distribution and the absence of a single scale.

Draws the evidence behind the Methods statement that WV acquisition positions form a dense,
multi-scale field with no single spacing. Imaged area and observational reach are therefore
quantified on an imposed H3 grid.

Reads two tables written by analysis/acquisition_geometry/acquisition_geometry.py and computes
nothing of its own, so the numbers on the figure and the numbers in paper_values.csv come from
one place. Run the producer with --sweep first, or reproduce.sh, which does.

Palette and standards: Okabe-Ito for categorical series, 210 mm width,
8 pt lettering, no line thinner than 1 pt, sentence case throughout, no on-figure title.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter


def find_root(start):
    for c in [start] + list(start.parents):
        if (c / "paths.sh").exists():
            return c
    sys.exit("repo root not found (no paths.sh above this script)")


ROOT = find_root(Path(__file__).resolve().parent)
sys.path.insert(0, str(ROOT / "figures" / "python"))
import _isw_maps as M  # noqa: E402

SCRIPT = "figures/python/plot_acquisition_geometry.py"
ACQ_OUT = ROOT / "analysis" / "acquisition_geometry" / "output"
NN_HIST = ACQ_OUT / "acq_geometry_nn_hist.csv"
SWEEP = ACQ_OUT / "acq_geometry_sweep.csv"
SUMMARY = ACQ_OUT / "acq_geometry_summary.csv"

# Okabe-Ito. Blue carries the measured series in every panel; vermillion is reserved for the
# summary statistics drawn over panel a, and black for the mission's nominal figure, so a
# reader never has to tell two data series apart by colour alone.
BLUE = "#0072B2"
VERMILLION = "#D55E00"
BLACK = "#000000"

NOMINAL_TRACK_KM = 100.0     # Torres et al. 2012, single-track along-orbit spacing
LINE = 1.0                   # the >= 1 pt floor; nothing here needs to be thinner
FIG_W_IN = 8.268             # 210 mm, A4 page width
FIG_H_IN = 3.15              # 80 mm; three panels in a row, wider than tall

# Thousands separated by commas, which matplotlib does not do by default
# and which matters on the spot-count axis, where the values run into five figures.
THOUSANDS = FuncFormatter(lambda v, _: f"{v:,.0f}")


def read_table(path):
    """Read one of the producer's tables, skipping its provenance comment lines."""
    if not path.is_file():
        sys.exit(f"missing producer output: {path}\n"
                 f"run acquisition_geometry.py --sweep first (reproduce.sh does).")
    header = {}
    rows = []
    cols = None
    with path.open() as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            if line.startswith("#"):
                for token in line.lstrip("# ").split():
                    if "=" in token:
                        k, v = token.split("=", 1)
                        header[k] = v
                continue
            if cols is None:
                cols = line.split(",")
                continue
            rows.append(line.split(","))
    if cols is None or not rows:
        sys.exit(f"producer output has no data rows: {path}")
    out = {c: np.array([r[i] for r in rows]) for i, c in enumerate(cols)}
    return out, header


def read_kv(path):
    d = {}
    with path.open() as fh:
        next(fh, None)
        for line in fh:
            if "," in line:
                k, v = line.rstrip("\n").split(",", 1)
                d[k] = v
    return d


def panel_a(ax, hist, stats):
    lo = hist["bin_lo_km"].astype(float)
    hi = hist["bin_hi_km"].astype(float)
    count = hist["count"].astype(float)
    # Step rather than bars: 72 log bins drawn as bars leaves the edges thicker than the
    # bins at the narrow end, which reads as data.
    edges = np.append(lo, hi[-1])
    ax.stairs(count, edges, fill=True, color=BLUE, alpha=0.85, linewidth=0)
    med = float(stats["acq_spot_nn_spacing_median_km"])
    p05 = float(stats["acq_spot_nn_spacing_p05_km"])
    p95 = float(stats["acq_spot_nn_spacing_p95_km"])
    ax.axvline(med, color=VERMILLION, lw=LINE, zorder=3)
    ax.axvspan(p05, p95, color=VERMILLION, alpha=0.12, lw=0, zorder=0)
    ax.axvline(NOMINAL_TRACK_KM, color=BLACK, lw=LINE, ls=(0, (2, 2)), zorder=3)
    ax.set_xscale("log")
    # Clip to the populated range. The bins run down to 0.1 km, but a spot is defined by the
    # 0.1 deg grid-snap, which merges anything closer than about 11 km. The empty decades on
    # the left are that aggregation showing through; drawn, they would read as a floor in the
    # spacing, and the sweep in b and c shows there is none.
    nz = np.flatnonzero(count)
    ax.set_xlim(lo[nz[0]] / 1.3, max(hi[nz[-1]], NOMINAL_TRACK_KM * 1.4))
    ax.set_ylim(0, count.max() * 1.08)
    ax.set_xlabel("Nearest-neighbour spacing (km)")
    ax.set_ylabel("Acquisition spots")
    ax.yaxis.set_major_formatter(THOUSANDS)


def panel_line(ax, r, y, ylabel, comma=False):
    ax.plot(r, y, marker="o", ms=2.5, lw=LINE, color=BLUE)
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_ylim(0, y.max() * 1.08)
    ax.set_xlabel("Merge radius (km)")
    ax.set_ylabel(ylabel)
    if comma:
        ax.yaxis.set_major_formatter(THOUSANDS)


def main():
    M.use_sans_serif()
    plt.rcParams.update({
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": LINE,
        "xtick.major.width": LINE,
        "ytick.major.width": LINE,
        "xtick.minor.width": LINE,
        "ytick.minor.width": LINE,
    })

    hist, hist_hdr = read_table(NN_HIST)
    sweep, sweep_hdr = read_table(SWEEP)
    stats = read_kv(SUMMARY)
    if hist_hdr.get("input_clean_sha256") != sweep_hdr.get("input_clean_sha256"):
        sys.exit("the two producer tables were computed from different clean archives; "
                 "re-run acquisition_geometry.py --sweep")
    if stats.get("input_clean_sha256") != hist_hdr.get("input_clean_sha256"):
        sys.exit("the summary sidecar and the tables disagree on the clean archive; "
                 "re-run acquisition_geometry.py --sweep")

    r = sweep["r_km"].astype(float)
    n_spots = sweep["n_spots"].astype(float)
    p95_med = sweep["p95_med_km"].astype(float)

    fig, axes = plt.subplots(1, 3, figsize=(FIG_W_IN, FIG_H_IN))
    fig.patch.set_facecolor("white")
    panel_a(axes[0], hist, stats)
    panel_line(axes[1], r, n_spots, "Recovered spots", comma=True)
    panel_line(axes[2], r, p95_med, "Median within-spot p95 radius (km)")
    for ax, letter in zip(axes, "abc"):
        ax.set_facecolor("white")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_title(letter, loc="left", fontsize=8, fontweight="bold")
    fig.tight_layout(pad=0.6, w_pad=1.4)

    out_png = M.FIGURE_OUTPUT_DIR / f"isw_acquisition_geometry_{M.run_stamp()}.png"
    M.stamp_and_log(fig, out_png, dpi=600, script=SCRIPT)
    plt.close(fig)

    M.write_sidecar(
        M.FIGURE_OUTPUT_DIR / "isw_acquisition_geometry.stats.csv",
        {
            "nn_hist_bins": len(hist["count"]),
            "nn_hist_lo_km": hist["bin_lo_km"][0],
            "nn_hist_hi_km": hist["bin_hi_km"][-1],
            "sweep_radii": len(r),
            "sweep_r_min_km": f"{r.min():g}",
            "sweep_r_max_km": f"{r.max():g}",
            "sweep_n_spots_min": int(n_spots.min()),
            "sweep_n_spots_max": int(n_spots.max()),
            "nominal_track_spacing_km": f"{NOMINAL_TRACK_KM:g}",
            "input_clean_sha256": hist_hdr.get("input_clean_sha256", ""),
        },
    )
    print(f"  figure  -> {out_png.name}")


if __name__ == "__main__":
    main()
