#!/usr/bin/env python3
"""Which cells and which clusters carry the confirmed positives?

Two things live here. One is a naming check: a ranking of cells and clusters by
confirmed positives, from which the regions named in the Results are read. The other
is a per-cell test: an exact binomial against the global reviewed-set rate, with
Benjamini-Hochberg control.

Two geometric labels per cell:
  - the World Seas IHO v3 polygon containing the cell centre;
  - the study regions whose bounding box touches the cell, which is what
    "already reported in the literature" has to mean if it is to be checkable.

Cells are equal-area, so positives per cell is the density and needs no
normalisation to be ranked. The per-cell rate (positives / vignettes) is carried
alongside with a Wilson interval, because a cell can rank high on count by being
imaged often, and the rate shows when it does.

The positive-bearing cells are also grouped into connected components on the r2 grid
and the clusters ranked. A *centre* is the narrower object, the one the paper claims:
a connected component of cells that each clear the test on their own. The looser
cluster ranking is the descriptive naming check.

Reads only. Writes five CSVs under analysis/hotspots/output/. The centres figure
depends on it: plot_centres.py reads these CSVs and never the archive.

Needs scipy for the exact binomial tail; everything else is numpy and pandas.

Run:
    python3 analysis/hotspots/rank_positive_cells.py
"""

import argparse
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
# The Wilson helper lives with the zonal profile, which is the other place in the
# project that puts an interval on a small-denominator rate. Importing it keeps one
# definition.
from plot_hotspots_zonal import wilson_interval  # noqa: E402

OUTDIR = ROOT / "analysis" / "hotspots" / "output"
CELL_CSV = OUTDIR / "positive_cell_rank.csv"
CLUSTER_CSV = OUTDIR / "positive_cluster_rank.csv"
BAND_CSV = OUTDIR / "latitude_band_review.csv"
TEST_CSV = OUTDIR / "positive_cell_test.csv"
CENTRE_CSV = OUTDIR / "positive_centre_rank.csv"

RES = 2                      # the resolution Fig. 2 bins at; same binning, same cells
ALPHA = 0.05                 # BH false-discovery rate

# Approximate boxes for the three regions the paper names, used only to look up
# where they land in the ranking. Nothing written to the CSVs depends on them; a
# box slightly wrong changes only the last printed section.
NAMED_CLAIMS = {
    "Amazon shelf break / deep tropical Atlantic": (0.0, 12.0, -55.0, -40.0),
    "Mascarene Plateau":                           (-25.0, -5.0, 50.0, 65.0),
    "Equatorial Pacific cold tongue":              (-5.0, 8.0, -140.0, -85.0),
}


def sea_names_for_cells(cells):
    """World Seas IHO v3 polygon containing each cell centre. Run over a few
    thousand cell centres, so the tree build dominates."""
    from shapely import STRtree, points
    from cartopy.io.shapereader import Reader

    shp = M.WORLD_SEAS_SHP
    if not shp.is_file():
        sys.exit(f"World Seas shapefile not found: {shp}")
    recs = list(Reader(str(shp)).records())
    names = [r.attributes.get("NAME") for r in recs]
    tree = STRtree([r.geometry for r in recs])

    import h3
    centres = [h3.cell_to_latlng(c) for c in cells]
    lat = np.array([p[0] for p in centres])
    lon = np.array([p[1] for p in centres])
    out = ["(no World Seas polygon)"] * len(cells)
    pt_idx, poly_idx = tree.query(points(lon, lat), predicate="within")
    for i, j in zip(pt_idx, poly_idx):
        out[i] = names[j]
    return out, lat, lon


def literature_cell_map(res):
    """cell -> the study regions whose bounding box touches it. Built with the
    same cells_touching_box the reach numerator uses, so a region counts as
    covering a cell here exactly when it counts there."""
    lit = M.load_literature_data(M.resolve_literature(None))
    hits = {}
    for _, row in lit.iterrows():
        label = f"{row['paper_id']}:{str(row['region'])[:40]}"
        for c in M.cells_touching_box(row["lat_min"], row["lat_max"],
                                      row["lon_min"], row["lon_max"], res):
            hits.setdefault(c, []).append(label)
    print(f"[literature] {len(lit)} regions touch {len(hits):,} distinct r{res} cells")
    return hits


def weighted_lon(lon, w):
    """Circular mean, because a Pacific cluster straddling the dateline would
    otherwise average to somewhere near the prime meridian."""
    r = np.radians(lon)
    ang = np.arctan2(np.average(np.sin(r), weights=w),
                     np.average(np.cos(r), weights=w))
    return float((np.degrees(ang) + 180.0) % 360.0 - 180.0)


def summarise_clusters(comps, cell_df, counts_pos, counts_all, counts_val, lit):
    """One row per connected component, ranked by pooled positives.

    Called twice on different inputs: over every positive-bearing cell, which is the
    descriptive naming check, and over the cells that individually clear BH, which
    is a centre. Same code both times, so the two
    cannot end up describing their components differently.
    """
    rows = []
    for comp in comps:
        cp = sum(counts_pos.get(c, 0) for c in comp)
        ca = sum(counts_all.get(c, 0) for c in comp)
        cv = sum(counts_val.get(c, 0) for c in comp)
        sub = cell_df[cell_df["cell"].isin(comp)]
        w = sub["positives"].to_numpy(dtype=float)
        sea_totals = sub.groupby("sea")["positives"].sum().sort_values(ascending=False)
        regions = sorted({r for c in comp for r in lit.get(c, [])})
        rows.append({
            "n_cells": len(comp),
            "n_novel_cells": int((sub["n_lit_regions"] == 0).sum()),
            "positives": int(cp),
            "validated": int(cv),
            "vignettes": int(ca),
            "validated_frac_pct": round(100.0 * cv / ca, 2) if ca else float("nan"),
            "rate_pct": round(100.0 * cp / ca, 3) if ca else float("nan"),
            "rate_of_validated_pct": round(100.0 * cp / cv, 3) if cv else float("nan"),
            "centroid_lat": round(float(np.average(sub["lat"], weights=w)), 2),
            "centroid_lon": round(weighted_lon(sub["lon"].to_numpy(dtype=float), w), 2),
            "dominant_sea": sea_totals.index[0],
            "seas": "; ".join(f"{s} ({n})" for s, n in sea_totals.head(4).items()),
            "n_lit_regions": len(regions),
            "lit_regions": "; ".join(regions[:8]),
            "seed_cell": min(comp),
        })
    if not rows:
        return pd.DataFrame()
    df = (pd.DataFrame(rows)
          .sort_values(["positives", "seed_cell"], ascending=[False, True])
          .reset_index(drop=True))
    df.insert(0, "rank", df.index + 1)
    return df


def cluster_cells(cells):
    """Connected components over the positive-bearing cells, k=1 adjacency on the
    H3 grid. Flood fill; the set is a few thousand cells and the components are
    small."""
    import h3
    remaining = set(cells)
    clusters = []
    # Seed in sorted order rather than popping from the set: an arbitrary seed order
    # gives arbitrary tie-breaking among clusters with equal positive counts, and the
    # ranks below the top few moved between runs on identical data before this.
    for seed in sorted(cells):
        if seed not in remaining:
            continue
        remaining.discard(seed)
        comp = {seed}
        stack = [seed]
        while stack:
            c = stack.pop()
            for n in h3.grid_disk(c, 1):
                if n in remaining:
                    remaining.discard(n)
                    comp.add(n)
                    stack.append(n)
        clusters.append(comp)
    return clusters


def bh_fdr(p):
    """Benjamini-Hochberg adjusted p-values. Monotone in p and capped at 1, so a
    threshold on the output is equivalent to the step-up procedure on the input."""
    p = np.asarray(p, dtype=float)
    m = p.size
    order = np.argsort(p)
    scaled = p[order] * m / np.arange(1, m + 1)
    # Enforce monotonicity from the largest p downwards, or a small p sitting behind a
    # large one gets an adjusted value above its neighbour's.
    q = np.minimum.accumulate(scaled[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(q, 1.0)
    return out


def elevated_cells(counts_pos, counts_val, alpha):
    """Per-cell one-sided exact binomial test against the global reviewed-set rate.

    The denominator is validated vignettes. Review is allocated across model-confidence
    bands, and its coverage varies between cells by more than an order of magnitude, so a
    test against the vignette count would partly test where review has reached. Every
    confidence band above 0.1 is reviewed at 95-100%, and the lowest band is sampled.

    The family is every cell holding at least one reviewed vignette, which is where the
    question is answerable at all. Restricting it to positive-bearing cells would drop
    the reviewed-but-empty cells from the multiplicity correction while still using them
    in the null rate.

    Exact binomial: counts per cell are of order ten, too few for the normal approximation.

    What this cannot say: a cell the classifier never fired in was never reviewed, so a
    non-significant result is not evidence of absence. The test is conditioned on
    classifier recall throughout, and the occurrence field is a wind-limited lower bound
    besides. The low-confidence band is reviewed as a sample, so archive-wide
    completeness can be estimated from it; per-cell completeness, which this test
    needs, cannot.
    """
    try:
        from scipy.stats import binom
    except ImportError:
        sys.exit("scipy is needed for the exact binomial tail.\n"
                 "  pip install -r figures/python/requirements.lock.txt")

    cells = sorted(c for c, n in counts_val.items() if n >= 1)
    if not cells:
        sys.exit("no cell holds a reviewed vignette; nothing to test")
    n = np.array([counts_val[c] for c in cells], dtype=float)
    k = np.array([counts_pos.get(c, 0) for c in cells], dtype=float)
    p0 = float(k.sum() / n.sum())
    pval = binom.sf(k - 1, n, p0)        # P(X >= k) under the global rate
    q = bh_fdr(pval)
    df = pd.DataFrame({
        "cell": cells,
        "positives": k.astype(int),
        "validated": n.astype(int),
        "rate_of_validated_pct": np.round(100.0 * k / n, 3),
        "p_value": pval,
        "q_value": q,
        "elevated": q <= alpha,
    }).sort_values(["q_value", "p_value", "cell"]).reset_index(drop=True)
    return df, p0


def latitude_bands(lat, pos, val, width=5.0):
    """Per-band positives, validated and vignette counts on the same 5-degree bands
    the zonal profile uses (band = floor(lat / width) * width). Computed here
    apart from the zonal figure's code, so the two cross-check each other."""
    edges = np.floor(lat / width) * width
    rows = []
    for b in np.unique(edges):
        m = edges == b
        n_all = int(m.sum())
        n_val = int((m & val).sum())
        n_pos = int((m & pos).sum())
        rows.append({
            "band_south": b,
            "band_north": b + width,
            "positives": n_pos,
            "validated": n_val,
            "vignettes": n_all,
            "validated_frac_pct": round(100.0 * n_val / n_all, 3) if n_all else float("nan"),
            "rate_pct": round(100.0 * n_pos / n_all, 4) if n_all else float("nan"),
            "rate_of_validated_pct": round(100.0 * n_pos / n_val, 3) if n_val else float("nan"),
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clean", default=None, help="cleaned archive (default: canonical)")
    ap.add_argument("--res", type=int, default=RES, help=f"H3 resolution (default {RES})")
    ap.add_argument("--top-cells", type=int, default=25)
    ap.add_argument("--top-clusters", type=int, default=15)
    args = ap.parse_args()
    t0 = time.perf_counter()

    arch = M.load_clean_archive(M.resolve_clean(args.clean))
    lat = arch["lat"].to_numpy()
    lon = arch["lon"].to_numpy()
    pos = arch["human_positive"].to_numpy(dtype=bool)
    val = arch["human_validated"].to_numpy(dtype=bool)

    # A positive that is not flagged validated would mean the two columns are not
    # nested, and every rate below would be measuring something other than what it
    # says.
    orphan = int((pos & ~val).sum())
    if orphan:
        print(f"[flags] WARNING {orphan:,} confirmed positives are not flagged "
              f"human_validated; positives are not a subset of the reviewed set")
    print(f"[flags] validated fraction of the archive: "
          f"{100.0 * val.sum() / len(arch):.2f}%")

    t1 = time.perf_counter()
    counts_pos = M.h3_count_cells(lat[pos], lon[pos], args.res)
    counts_val = M.h3_count_cells(lat[val], lon[val], args.res)
    counts_all = M.h3_count_cells(lat, lon, args.res)
    print(f"[h3] binned {len(arch):,} vignettes and {int(pos.sum()):,} positives to "
          f"r{args.res} in {time.perf_counter() - t1:.1f}s; "
          f"{len(counts_pos):,} cells carry a positive, {len(counts_all):,} occupied")

    cells = sorted(counts_pos, key=lambda c: -counts_pos[c])
    seas, clat, clon = sea_names_for_cells(cells)
    lit = literature_cell_map(args.res)

    n_pos = np.array([counts_pos[c] for c in cells], dtype=float)
    n_all = np.array([counts_all.get(c, 0) for c in cells], dtype=float)
    n_val = np.array([counts_val.get(c, 0) for c in cells], dtype=float)
    lo, hi = wilson_interval(n_pos, n_all)
    # Over the reviewed set instead: if review is spatially even this tracks the
    # column above by a constant factor, and if it does not, the difference is the
    # answer to whether the ranking is partly a map of review effort.
    vlo, vhi = wilson_interval(n_pos, np.where(n_val > 0, n_val, np.nan))

    cell_df = pd.DataFrame({
        "cell": cells,
        "lat": np.round(clat, 3),
        "lon": np.round(clon, 3),
        "sea": seas,
        "positives": n_pos.astype(int),
        "validated": n_val.astype(int),
        "vignettes": n_all.astype(int),
        "validated_frac_pct": np.round(100.0 * n_val / np.where(n_all > 0, n_all, np.nan), 2),
        "rate_pct": np.round(100.0 * n_pos / np.where(n_all > 0, n_all, np.nan), 3),
        "rate_lo_pct": np.round(100.0 * lo, 3),
        "rate_hi_pct": np.round(100.0 * hi, 3),
        "rate_of_validated_pct": np.round(100.0 * n_pos / np.where(n_val > 0, n_val, np.nan), 3),
        "rate_of_validated_lo_pct": np.round(100.0 * vlo, 3),
        "rate_of_validated_hi_pct": np.round(100.0 * vhi, 3),
        "n_lit_regions": [len(lit.get(c, [])) for c in cells],
        "lit_regions": ["; ".join(lit.get(c, [])) for c in cells],
    })

    impossible = cell_df[cell_df["positives"] > cell_df["validated"]]
    if len(impossible):
        print(f"[flags] WARNING {len(impossible)} cells hold more positives than "
              f"validated vignettes; the per-cell counts are inconsistent")

    # The per-cell test. Run over every reviewed cell, then joined back so the ranking and
    # the test cannot drift apart in two files.
    test_df, p0 = elevated_cells(counts_pos, counts_val, ALPHA)
    cell_df = cell_df.merge(test_df[["cell", "p_value", "q_value", "elevated"]],
                            on="cell", how="left")

    comps = cluster_cells(set(cells))
    cluster_df = summarise_clusters(comps, cell_df, counts_pos, counts_all, counts_val, lit)

    # A centre: a connected component of cells that each clear BH on their own.
    # The component gets no second test: its cells were selected for being elevated,
    # so a test of the pooled count against the same null would be significant by
    # construction. Every cell in a centre already carries its own q.
    hot_cells = set(test_df.loc[test_df["elevated"], "cell"])
    centre_df = summarise_clusters(cluster_cells(hot_cells), cell_df,
                                   counts_pos, counts_all, counts_val, lit)

    OUTDIR.mkdir(parents=True, exist_ok=True)
    cell_df.to_csv(CELL_CSV, index=False)
    cluster_df.to_csv(CLUSTER_CSV, index=False)
    test_df.to_csv(TEST_CSV, index=False)
    if len(centre_df):
        centre_df.to_csv(CENTRE_CSV, index=False)

    hot = test_df[test_df["elevated"]]
    print(f"\n--- per-cell exact binomial vs the global reviewed-set rate "
          f"(BH q <= {ALPHA}) ---")
    print(f"null rate p0 : {100.0 * p0:.3f}% of reviewed vignettes")
    print(f"family       : {len(test_df):,} cells with at least one reviewed vignette")
    print(f"elevated     : {len(hot):,} cells "
          f"({100.0 * len(hot) / len(test_df):.1f}% of the family), "
          f"holding {int(hot['positives'].sum()):,} of "
          f"{int(test_df['positives'].sum()):,} positives")
    if len(hot):
        named = hot.merge(cell_df[["cell", "lat", "lon", "sea", "n_lit_regions"]],
                          on="cell", how="left")
        print(f"{'lat':>7s} {'lon':>8s} {'pos':>6s} {'val':>8s} {'ofval%':>7s} "
              f"{'q':>10s} {'lit':>4s}  sea")
        for _, r in named.head(args.top_cells).iterrows():
            print(f"{r['lat']:7.2f} {r['lon']:8.2f} {int(r['positives']):6d} "
                  f"{int(r['validated']):8d} {r['rate_of_validated_pct']:7.2f} "
                  f"{r['q_value']:10.2e} {int(r['n_lit_regions']):4d}  "
                  f"{str(r['sea'])[:34]}")
        novel = named[named["n_lit_regions"] == 0]
        print(f"[novelty] {len(novel):,} of {len(hot):,} elevated cells touch no "
              f"published study region, holding {int(novel['positives'].sum()):,} positives")

    print(f"\n--- top {args.top_cells} cells by confirmed positives (r{args.res}) ---")
    print(f"{'lat':>7s} {'lon':>8s} {'pos':>6s} {'val':>8s} {'vig':>8s} "
          f"{'val%':>6s} {'rate%':>7s} {'ofval%':>7s} {'lit':>4s}  sea")
    for _, r in cell_df.head(args.top_cells).iterrows():
        print(f"{r['lat']:7.2f} {r['lon']:8.2f} {r['positives']:6d} "
              f"{r['validated']:8d} {r['vignettes']:8d} {r['validated_frac_pct']:6.2f} "
              f"{r['rate_pct']:7.2f} {r['rate_of_validated_pct']:7.2f} "
              f"{r['n_lit_regions']:4d}  {str(r['sea'])[:34]}")

    print(f"\n--- top {args.top_clusters} clusters (k=1 connected, r{args.res}) ---")
    print(f"{'#':>3s} {'cells':>5s} {'pos':>7s} {'val%':>6s} {'rate%':>7s} {'ofval%':>7s} "
          f"{'lat':>7s} {'lon':>8s} {'lit':>4s}  dominant sea")
    for _, r in cluster_df.head(args.top_clusters).iterrows():
        print(f"{r['rank']:3d} {r['n_cells']:5d} {r['positives']:7d} "
              f"{r['validated_frac_pct']:6.2f} {r['rate_pct']:7.2f} "
              f"{r['rate_of_validated_pct']:7.2f} "
              f"{r['centroid_lat']:7.2f} {r['centroid_lon']:8.2f} "
              f"{r['n_lit_regions']:4d}  {str(r['dominant_sea'])[:34]}")

    print(f"\n--- centres: connected components of BH-significant cells (r{args.res}) ---")
    if len(centre_df):
        multi = centre_df[centre_df["n_cells"] > 1]
        print(f"{len(centre_df)} centres over {int(centre_df['n_cells'].sum())} elevated "
              f"cells; {len(multi)} span more than one cell, "
              f"{len(centre_df) - len(multi)} are single cells")
        print(f"{'#':>3s} {'cells':>5s} {'novel':>5s} {'pos':>7s} {'ofval%':>7s} "
              f"{'lat':>7s} {'lon':>8s} {'lit':>4s}  dominant sea")
        for _, r in centre_df.head(args.top_clusters).iterrows():
            print(f"{r['rank']:3d} {r['n_cells']:5d} {r['n_novel_cells']:5d} "
                  f"{r['positives']:7d} {r['rate_of_validated_pct']:7.2f} "
                  f"{r['centroid_lat']:7.2f} {r['centroid_lon']:8.2f} "
                  f"{r['n_lit_regions']:4d}  {str(r['dominant_sea'])[:34]}")
        untouched = centre_df[centre_df["n_lit_regions"] == 0]
        print(f"[novelty] {len(untouched)} centres touch no published study region, "
              f"holding {int(untouched['positives'].sum()):,} positives")
    else:
        print("no cell cleared BH; there are no centres to report")

    print("\n--- where the three named regions land ---")
    for label, (la0, la1, lo0, lo1) in NAMED_CLAIMS.items():
        sel = cell_df[(cell_df["lat"] >= la0) & (cell_df["lat"] <= la1)
                      & (cell_df["lon"] >= lo0) & (cell_df["lon"] <= lo1)]
        csel = cluster_df[(cluster_df["centroid_lat"] >= la0)
                          & (cluster_df["centroid_lat"] <= la1)
                          & (cluster_df["centroid_lon"] >= lo0)
                          & (cluster_df["centroid_lon"] <= lo1)]
        best = int(csel["rank"].min()) if len(csel) else None
        share = 100.0 * sel["positives"].sum() / cell_df["positives"].sum()
        print(f"{label:46s} {int(sel['positives'].sum()):7,d} positives "
              f"({share:5.2f}% of all) in {len(sel):3d} cells; "
              f"best cluster rank {best if best else 'none'}; "
              f"lit regions touching {int(sel['n_lit_regions'].sum())}")

    band_df = latitude_bands(lat, pos, val)
    band_df.to_csv(BAND_CSV, index=False)
    occupied = band_df[band_df["vignettes"] >= 100]
    print("\n--- 5 degree latitude bands (>= 100 vignettes), the zonal profile's bands ---")
    print(f"{'band':>12s} {'pos':>6s} {'val':>9s} {'vig':>10s} {'val%':>6s} "
          f"{'rate%':>7s} {'ofval%':>7s}")
    for _, r in occupied.iterrows():
        # iterrows upcasts a mixed-dtype row to float, so the counts need casting back
        print(f"{r['band_south']:6.0f}..{r['band_north']:4.0f} {int(r['positives']):6d} "
              f"{int(r['validated']):9d} {int(r['vignettes']):10d} "
              f"{r['validated_frac_pct']:6.2f} "
              f"{r['rate_pct']:7.3f} {r['rate_of_validated_pct']:7.2f}")
    vf = occupied["validated_frac_pct"]
    spread = vf.max() / max(vf.min(), 1e-9)
    print(f"[bands] validated fraction across bands: min {vf.min():.2f}%, "
          f"median {vf.median():.2f}%, max {vf.max():.2f}% "
          f"(ratio {spread:.1f}x); the denominator change matters most where this "
          f"is furthest from 1")

    print(f"\ncells   -> {CELL_CSV.relative_to(ROOT)}")
    print(f"test    -> {TEST_CSV.relative_to(ROOT)}")
    print(f"bands   -> {BAND_CSV.relative_to(ROOT)}")
    if len(centre_df):
        print(f"centres -> {CENTRE_CSV.relative_to(ROOT)}")
    print(f"clusters-> {CLUSTER_CSV.relative_to(ROOT)}  "
          f"({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
