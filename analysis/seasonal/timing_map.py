#!/usr/bin/env python3
"""The timing map.

Two Robinson panels at H3 resolution 2, centered on 161 W (seam at 19 E) as every other map: a, the month of maximum
of corrected occurrence; b, its annual amplitude. A cell is colored only where it is mapped (at least
[timing] min_positives positives, and its annual term passing Benjamini-Hochberg at fdr_alpha).
Tabulated cells that are not mapped are drawn as gray outlines, so the map shows where
the test was tried and failed. A gray fill was tried and dropped: twilight's ends,
December and January, are near-white, and the gray read as either.

Standards through figures/python/_isw_maps.py (fonts, coastline, grid) and the
antimeridian handling of plot_centres.hex_polys. Month of maximum is cyclic, and viridis would put
December and January at opposite ends, so panel a takes matplotlib's "twilight", a perceptually
uniform cyclic map. Panel b is
viridis, capped at the 95th percentile of the mapped cells with an extended bar.

Writes into the run folder only.

    python analysis/seasonal/timing_map.py --selftest
    python analysis/seasonal/timing_map.py --run-dir runs/<run>
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

FIGSIZE = (8.268, 8.2)
DPI = 300
UNMAPPED = "#8c8c8c"


def cells_to_draw(t, cfg):
    """Mapped and tabulated-but-not-mapped cells at the baseline minimum."""
    m = cfg["timing"]["min_positives"]
    mapped = t[t[f"mapped_min{m}"]].reset_index(drop=True)
    other = t[t[f"tabulated_min{m}"] & ~t[f"mapped_min{m}"]].reset_index(drop=True)
    return mapped, other, m


def amplitude_cap(amp, pct=95):
    return float(np.percentile(amp, pct))


def selftest():
    fails = []

    def check(name, got, want):
        ok = got == want
        print(f"  {name}: {'PASS' if ok else 'FAIL'}" + ("" if ok else f" (got {got}, want {want})"))
        if not ok:
            fails.append(name)

    cfg = {"timing": {"min_positives": 20}}
    # Four cells: mapped; tabulated, not mapped; neither; mapped. Drawn: two mapped, one gray.
    t = pd.DataFrame({"h3": list("abcd"), "tabulated_min20": [True, True, False, True],
                      "mapped_min20": [True, False, False, True]})
    mp, ot, m = cells_to_draw(t, cfg)
    check("cells to draw", (list(mp["h3"]), list(ot["h3"]), m), (["a", "d"], ["b"], 20))
    # 95th percentile of 1..21 (numpy linear): rank 0.95 x 20 = 19, the 20th value, 20.0
    check("amplitude cap", amplitude_cap(np.arange(1, 22)), 20.0)
    print(f"=== {'all passed' if not fails else str(len(fails)) + ' failed: ' + ', '.join(fails)} ===")
    return not fails


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run-dir", type=Path)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.run_dir is None:
        sys.exit("refusing: --run-dir is required")
    src = a.run_dir / "timing" / "cell_timing.csv"
    c.require(src)
    tick = time.time()

    # the map stack is imported here so the self-test runs without cartopy's start-up cost
    import cartopy.crs as ccrs
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    sys.path.insert(0, str(c.REPO_ROOT / "figures" / "python"))
    import _isw_maps as M  # noqa: E402
    from plot_centres import hex_polys  # noqa: E402

    cfg = c.load_config()
    t = pd.read_csv(src)
    mapped, other, mmin = cells_to_draw(t, cfg)
    if mapped.empty:
        sys.exit(f"refusing: no mapped cell at min_positives {mmin}")
    cap = amplitude_cap(mapped["amplitude"])
    print(f"[input] {len(t):,} cells; {len(mapped):,} mapped and {len(other):,} tabulated but not mapped at "
          f"min {mmin}; amplitude cap {cap:.2f} (p95), {int((mapped['amplitude'] > cap).sum())} cells above")

    M.use_sans_serif()
    M.ensure_natural_earth()
    fig = plt.figure(figsize=FIGSIZE, dpi=DPI, facecolor="white")
    proj = ccrs.Robinson(central_longitude=M.CENTRAL_LONGITUDE)
    panels = [("a", "month of maximum", mapped["phase"], "twilight", (0.5, 12.5), "neither"),
              ("b", "annual amplitude (over the cell's mean)", mapped["amplitude"], "viridis", (0.0, cap), "max")]
    gray_polys, _, _ = hex_polys(other["h3"].tolist(), np.zeros(len(other)))
    split = 0
    for i, (letter, label, vals, cmap, clim, ext) in enumerate(panels):
        y0 = 0.53 - 0.49 * i
        ax = fig.add_axes([0.045, y0, 0.86, 0.44], projection=proj)
        cax = fig.add_axes([0.915, y0 + 0.08, 0.016, 0.28])
        M.setup_panel(ax)
        ax.add_collection(PolyCollection(gray_polys, facecolors="none", edgecolors=UNMAPPED, linewidths=1.0,
                                         transform=ccrs.PlateCarree(), zorder=4))
        polys, v, split = hex_polys(mapped["h3"].tolist(), vals.to_numpy())
        pc = PolyCollection(polys, array=v, cmap=cmap, clim=clim, edgecolors="none", linewidths=0,
                            transform=ccrs.PlateCarree(), zorder=4)
        ax.add_collection(pc)
        cb = fig.colorbar(pc, cax=cax, extend=ext)
        if letter == "a":
            cb.set_ticks(range(1, 13))
            cb.set_ticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
        cb.set_label(label, fontsize=8)
        cb.ax.tick_params(labelsize=8)
        ax.text(0.0, 1.02, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", ha="left", va="bottom")

    out = a.run_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "seasonal_timing_map.png", dpi=DPI, facecolor="white")
    # no creation date, so a rebuild writes the same bytes
    fig.savefig(out / "seasonal_timing_map.pdf", facecolor="white", metadata={"CreationDate": None})
    cols = ["h3", "lat", "lon", "positives", "phase", "amplitude", "q"]
    pd.concat([mapped[cols].assign(drawn="mapped"), other[cols].assign(drawn="tabulated_not_mapped")]).sort_values(
        "h3").to_csv(out / "seasonal_timing_map.stats.csv", index=False)
    print(f"  wrote seasonal_timing_map.pdf, .png, .stats.csv; {split} cells split at the antimeridian")
    print(f"=== done, {time.time() - tick:.0f}s ===")


if __name__ == "__main__":
    main()
