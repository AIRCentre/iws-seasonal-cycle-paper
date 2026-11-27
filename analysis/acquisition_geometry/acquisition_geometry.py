#!/usr/bin/env python3
"""Acquisition geometry of the WV positions.

Characterises the spatial structure of the Sentinel-1 WV acquisition positions in
the cleaned archive and emits the three statistics behind the manuscript's
"denser-than-100 km, sub-kilometre repeatable, multi-scale" claim, plus a
metric,value sidecar carrying the SHA-256 of its input so build_paper_values.jl
can audit-gate it like every other producer.

Method: snap centroids to a 0.1 deg grid (~11 km at the equator, well below the inter-position spacing and
well above the ~0.2 km positional scatter) and merge 8-connected occupied cells
into one recovered spot per connected component, then measure
  - within-spot 95th-percentile radius (positional repeatability),
  - nearest-neighbour great-circle spacing between spot centres (effective field),
  - the fraction of spots with a neighbour within 50 km.
No single grid scale is recoverable: the metric sweep slides monotonically with
merge radius. These statistics are reported at the declared 0.1 deg aggregation; the
--sweep table shows the multi-scale behaviour and feeds no registry value.

Centroids come from the cleaned ocean archive via _isw_maps, the same centroids the
reach and figure producers use. The registry build reads the sidecar.

Run:
    python3 analysis/acquisition_geometry/acquisition_geometry.py
    python3 analysis/acquisition_geometry/acquisition_geometry.py --sweep
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

EARTH_R_KM = 6371.0088
SNAP_DEG = 0.1          # grid-snap size; the declared aggregation for the stats
NEIGHBOUR_KM = 50.0     # "has a close neighbour" threshold for the fraction stat


def find_root(start):
    for c in [start] + list(start.parents):
        if (c / "paths.sh").exists():
            return c
    sys.exit("repo root not found (no paths.sh above this script)")


ROOT = find_root(Path(__file__).resolve().parent)
sys.path.insert(0, str(ROOT / "figures" / "python"))
import _isw_maps as M  # noqa: E402

OUTDIR = ROOT / "analysis" / "acquisition_geometry" / "output"
SIDECAR = OUTDIR / "acq_geometry_summary.csv"
NN_HIST = OUTDIR / "acq_geometry_nn_hist.csv"
SWEEP = OUTDIR / "acq_geometry_sweep.csv"

# Log-spaced bins for the nearest-neighbour distribution. The claim the figure carries spans
# three decades, from a sub-kilometre tail to the 100 km nominal track spacing, and no linear
# bin width resolves both ends at once.
NN_HIST_BINS = 72
NN_HIST_LO_KM = 0.1
NN_HIST_HI_KM = 1000.0


# --- geometry helpers ---

def _to_unit_xyz(lat_deg, lon_deg):
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    cl = np.cos(lat)
    return np.column_stack([cl * np.cos(lon), cl * np.sin(lon), np.sin(lat)])


def _chord_to_gc_km(chord):
    chord = np.clip(chord, 0.0, 2.0)
    return EARTH_R_KM * 2.0 * np.arcsin(chord / 2.0)


def _gc_km_to_chord(d_km):
    return 2.0 * np.sin((d_km / EARTH_R_KM) / 2.0)


def _haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return EARTH_R_KM * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


class _UnionFind:
    def __init__(self, n):
        self.p = np.arange(n)
        self.sz = np.ones(n, dtype=np.int64)

    def find(self, i):
        p = self.p
        root = i
        while p[root] != root:
            root = p[root]
        while p[i] != root:
            p[i], i = root, p[i]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.sz[ra] < self.sz[rb]:
            ra, rb = rb, ra
        self.p[rb] = ra
        self.sz[ra] += self.sz[rb]


def recover_spots(lat, lon, snap_deg):
    """Snap to a fine grid, merge 8-connected occupied cells, return a spot label
    per input point plus the spot centroids."""
    ix = np.floor((lon + 180.0) / snap_deg).astype(np.int64)
    iy = np.floor((lat + 90.0) / snap_deg).astype(np.int64)

    cell_key = ix.astype(np.int64) * (1 << 20) + iy.astype(np.int64)
    uniq, inv = np.unique(cell_key, return_inverse=True)
    n_cells = uniq.size
    cell_ix = (uniq // (1 << 20)).astype(np.int64)
    cell_iy = (uniq % (1 << 20)).astype(np.int64)

    lut = {int(k): i for i, k in enumerate(uniq)}
    uf = _UnionFind(n_cells)
    for off_x in (-1, 0, 1):
        for off_y in (-1, 0, 1):
            if off_x == 0 and off_y == 0:
                continue
            nbr_key = (cell_ix + off_x) * (1 << 20) + (cell_iy + off_y)
            for ci in range(n_cells):
                j = lut.get(int(nbr_key[ci]))
                if j is not None:
                    uf.union(ci, j)

    cell_root = np.array([uf.find(i) for i in range(n_cells)])
    _, spot_of_cell = np.unique(cell_root, return_inverse=True)
    spot_label = spot_of_cell[inv]

    n_spots = int(spot_of_cell.max()) + 1 if n_cells else 0
    cx = np.bincount(spot_label, weights=lon, minlength=n_spots)
    cy = np.bincount(spot_label, weights=lat, minlength=n_spots)
    cnt = np.bincount(spot_label, minlength=n_spots).astype(float)
    spot_lon = cx / cnt
    spot_lat = cy / cnt
    return spot_label, spot_lat, spot_lon, cnt


def nn_spacing_km(spot_lat, spot_lon):
    if spot_lat.size < 2:
        return np.array([])
    xyz = _to_unit_xyz(spot_lat, spot_lon)
    tree = cKDTree(xyz)
    d, _ = tree.query(xyz, k=2)
    return _chord_to_gc_km(d[:, 1])


def within_spot_spread_km(lat, lon, spot_label, spot_lat, spot_lon, min_members=3):
    d = _haversine_km(lat, lon, spot_lat[spot_label], spot_lon[spot_label])
    order = np.argsort(spot_label)
    sl = spot_label[order]
    ds = d[order]
    bounds = np.searchsorted(sl, np.arange(sl.max() + 2)) if sl.size else np.array([0])
    p95, std, n = [], [], []
    for s in range(len(bounds) - 1):
        seg = ds[bounds[s]:bounds[s + 1]]
        if seg.size >= min_members:
            p95.append(np.percentile(seg, 95))
            std.append(seg.std())
            n.append(seg.size)
    return np.array(p95), np.array(std), np.array(n)


# --- scale sweep (--sweep only; feeds no registry value) ---

def _centroids(lat, lon, label, n_spots):
    cnt = np.bincount(label, minlength=n_spots).astype(float)
    cx = np.bincount(label, weights=lon, minlength=n_spots) / cnt
    cy = np.bincount(label, weights=lat, minlength=n_spots) / cnt
    return cy, cx, cnt


# Tiles for the pair search, in unit-sphere chord (0.05 is about 320 km). Any side above the largest
# radius's chord gives the same forest; the self-test checks two sides against each other.
SWEEP_TILE_CHORD = 0.05
# Added to every edge weight before the forest is taken: csgraph drops explicit zeros, and two vignettes
# can share a position (34 do on the export of 13 November). A uniform shift keeps the order of the edges.
_ZERO_EDGE_KM = 1e-9


def _forest(n, a, b, w):
    """A minimum spanning forest of the undirected graph with edges (a, b) of weight w (km)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import minimum_spanning_tree
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    e, first = np.unique(np.column_stack([lo, hi]), axis=0, return_index=True)
    g = coo_matrix((w[first] + _ZERO_EDGE_KM, (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    m = minimum_spanning_tree(g).tocoo()
    return m.row.astype(np.int64), m.col.astype(np.int64)


def spanning_edges(lat, lon, max_km, tile_chord=SWEEP_TILE_CHORD):
    """The edges of a minimum spanning forest of the graph joining every two points within max_km
    (great-circle distance by haversine), with their lengths. Single-linkage components at any radius
    r <= max_km are the components of the forest's edges of length <= r.

    Found tile by tile, so no more than one tile's pairs are held at once: each tile's points with a halo
    of every point within max_km's chord of the tile (an axis-aligned bound, so none is missed), its pairs,
    and that graph's forest. An edge a tile's forest leaves out is the longest edge of a cycle within the
    tile and joins nothing the shorter edges do not, so the forest of the union of the tile forests is a
    forest of the whole graph."""
    xyz = _to_unit_xyz(lat, lon)
    c = _gc_km_to_chord(max_km)
    if tile_chord <= c:
        raise ValueError(f"tile side {tile_chord} must exceed the largest radius's chord {c:.6f}")
    key = np.floor(xyz / tile_chord).astype(np.int64)
    tiles, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(tiles) + 1))
    lut = {tuple(k): t for t, k in enumerate(tiles.tolist())}
    offs = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)]
    ea, eb = [], []
    for t, k in enumerate(tiles.tolist()):
        core = order[bounds[t]:bounds[t + 1]]
        near = [lut.get((k[0] + i, k[1] + j, k[2] + m)) for i, j, m in offs]
        near = [order[bounds[s]:bounds[s + 1]] for s in near if s is not None]
        idx = core
        if near:
            cand = np.concatenate(near)
            lo = np.array(k) * tile_chord - c
            hi = (np.array(k) + 1) * tile_chord + c
            p = xyz[cand]
            idx = np.concatenate([core, cand[np.all((p >= lo) & (p <= hi), axis=1)]])
        if idx.size < 2:
            continue
        pairs = cKDTree(xyz[idx]).query_pairs(c, output_type="ndarray")
        if not len(pairs):
            continue
        a, b = idx[pairs[:, 0]], idx[pairs[:, 1]]
        del pairs
        d = _haversine_km(lat[a], lon[a], lat[b], lon[b])
        keep = d <= max_km
        a, b, d = a[keep], b[keep], d[keep]
        if not a.size:
            continue
        nodes, ab = np.unique(np.concatenate([a, b]), return_inverse=True)
        fa, fb = _forest(nodes.size, ab[:a.size], ab[a.size:], d)
        ea.append(nodes[fa])
        eb.append(nodes[fb])
    if not ea:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([])
    a, b = np.concatenate(ea), np.concatenate(eb)
    d = _haversine_km(lat[a], lon[a], lat[b], lon[b])
    a, b = _forest(lat.size, a, b, d)
    return a, b, _haversine_km(lat[a], lon[a], lat[b], lon[b])


def components_within(n, a, b, d, r_km):
    """Labels 0..k-1 of the components joined by the edges of length <= r_km."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    keep = d <= r_km
    g = coo_matrix((np.ones(int(keep.sum())), (a[keep], b[keep])), shape=(n, n))
    return connected_components(g, directed=False)[1]


def sweep_linkage(lat, lon, ladder_km, tile_chord=SWEEP_TILE_CHORD):
    n = lat.size
    a, b, d = spanning_edges(lat, lon, max(ladder_km), tile_chord)
    rows = []
    for r in sorted(ladder_km):
        label = components_within(n, a, b, d, r)
        n_spots = int(label.max()) + 1
        slat, slon, _ = _centroids(lat, lon, label, n_spots)
        nn = nn_spacing_km(slat, slon)
        p95, _, _ = within_spot_spread_km(lat, lon, label, slat, slon)
        rows.append({"r_km": r, "n_spots": n_spots,
                     "nn_med": float(np.median(nn)) if nn.size else float("nan"),
                     "p95_med": float(np.median(p95)) if p95.size else float("nan")})
    return rows


def _sweep_linkage_pairs(lat, lon, ladder_km):
    """The pairwise sweep: every pair within the largest radius held at once, unioned in
    order of length. Kept only for the self-test, which checks the forest against it on a sample."""
    n = lat.size
    xyz = _to_unit_xyz(lat, lon)
    pairs = cKDTree(xyz).query_pairs(_gc_km_to_chord(max(ladder_km)), output_type="ndarray")
    d = _haversine_km(lat[pairs[:, 0]], lon[pairs[:, 0]], lat[pairs[:, 1]], lon[pairs[:, 1]])
    order = np.argsort(d)
    pairs, d = pairs[order], d[order]
    uf = _UnionFind(n)
    pi = 0
    out = {}
    for r in sorted(ladder_km):
        while pi < len(d) and d[pi] <= r:
            uf.union(int(pairs[pi, 0]), int(pairs[pi, 1]))
            pi += 1
        out[r] = np.unique(np.array([uf.find(i) for i in range(n)]), return_inverse=True)[1]
    return out


def _same_partition(x, y):
    """True when two labelings group the points identically, whatever the label numbers."""
    pairs = np.unique(np.column_stack([x, y]), axis=0)
    return len(pairs) == len(np.unique(x)) == len(np.unique(y))


def selftest(sample=None):
    fails = []

    def check(name, ok, detail=""):
        print(f"  {name}: {'PASS' if ok else 'FAIL'}" + ("" if ok else f" ({detail})"))
        if not ok:
            fails.append(name)

    # Five points on the equator at longitudes 0, 0, 0.009, 0.027 and 0.1 deg. One degree of the equator
    # is 2 pi 6371.0088 / 360 = 111.1951 km, so the gaps are 0 (a shared position), 1.0008, 2.0015 and
    # 8.1172 km. Components: at 0.5 km {0,1} {2} {3} {4} = 4; at 1.5 km {0,1,2} {3} {4} = 3; at 2.5 km
    # {0,1,2,3} {4} = 2; at 10 km one. The shared position must join at every radius (a zero-length edge).
    lat = np.zeros(5)
    lon = np.array([0.0, 0.0, 0.009, 0.027, 0.1])
    ladder = [0.5, 1.5, 2.5, 10.0]
    for tile in (SWEEP_TILE_CHORD, 0.0016):   # 0.0016 just exceeds 10 km's chord, 0.00157: several tiles
        a, b, d = spanning_edges(lat, lon, max(ladder), tile)
        got = [int(components_within(5, a, b, d, r).max()) + 1 for r in ladder]
        check(f"line of points, tile {tile}: components 4, 3, 2, 1", got == [4, 3, 2, 1], got)
        check(f"line of points, tile {tile}: forest has 4 edges", len(a) == 4, len(a))
    check("forest edge lengths 0, 1.0008, 2.0015, 8.1172 km",
          np.allclose(np.sort(d), [0.0, 1.0008, 2.0015, 8.1172], atol=1e-4), np.sort(d))

    # The forest against the pairs it replaces, and two tile sides against each other, on a sample of the
    # archive (--selftest-sample N; skipped without it, since it reads the clean archive).
    if sample:
        arch = M.load_clean_archive(M.resolve_clean(None))
        rng = np.random.default_rng(20261116)
        pick = np.sort(rng.choice(len(arch), size=min(sample, len(arch)), replace=False))
        slat, slon = arch["lat"].to_numpy()[pick], arch["lon"].to_numpy()[pick]
        ladder = [12, 10, 8, 6, 4, 2, 1, 0.5, 0.25]
        old = _sweep_linkage_pairs(slat, slon, ladder)
        for tile in (SWEEP_TILE_CHORD, 0.005):
            a, b, d = spanning_edges(slat, slon, max(ladder), tile)
            same = [r for r in ladder if _same_partition(components_within(slat.size, a, b, d, r), old[r])]
            check(f"sample of {slat.size:,}, tile {tile}: same partition as the pairs at all {len(ladder)} radii",
                  len(same) == len(ladder), f"differs at {sorted(set(ladder) - set(same))}")
    print(f"=== {'all passed' if not fails else str(len(fails)) + ' failed: ' + ', '.join(fails)} ===")
    return not fails


def run_sweep(lat, lon, ladder_km, clean_sha):
    """Write the scale sweep as a table; figures/python/plot_acquisition_geometry.py draws it."""
    t0 = time.perf_counter()
    rows = sweep_linkage(lat, lon, ladder_km)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    lines = [f"# input_clean_sha256={clean_sha}", "r_km,n_spots,nn_med_km,p95_med_km"]
    for x in rows:
        lines.append(f"{x['r_km']:g},{x['n_spots']},{x['nn_med']:.4f},{x['p95_med']:.4f}")
    SWEEP.write_text("\n".join(lines) + "\n")
    print(f"  [sweep] {len(rows)} radii -> {SWEEP.relative_to(ROOT)} "
          f"({time.perf_counter() - t0:.0f}s)")
    return rows


def write_nn_hist(nn, clean_sha):
    """Bin the nearest-neighbour spacings here, so the figure re-derives nothing."""
    edges = np.geomspace(NN_HIST_LO_KM, NN_HIST_HI_KM, NN_HIST_BINS + 1)
    counts, _ = np.histogram(nn, bins=edges)
    below = int((nn < NN_HIST_LO_KM).sum())
    above = int((nn > NN_HIST_HI_KM).sum())
    if int(counts.sum()) + below + above != nn.size:
        sys.exit("nn histogram does not account for every spot; binning is wrong")
    OUTDIR.mkdir(parents=True, exist_ok=True)
    lines = [f"# input_clean_sha256={clean_sha}",
             f"# n_spots={nn.size} below_range={below} above_range={above}",
             "bin_lo_km,bin_hi_km,count"]
    for lo, hi, c in zip(edges[:-1], edges[1:], counts):
        lines.append(f"{lo:.6g},{hi:.6g},{int(c)}")
    NN_HIST.write_text("\n".join(lines) + "\n")
    print(f"  nn hist -> {NN_HIST.relative_to(ROOT)}  ({NN_HIST_BINS} bins, "
          f"{below} below and {above} above range)")


def main():
    ap = argparse.ArgumentParser(description="WV acquisition-geometry producer.")
    ap.add_argument("--snap-deg", type=float, default=SNAP_DEG,
                    help="grid-snap size in degrees (default %(default)s).")
    ap.add_argument("--sweep", action="store_true",
                    help="also run the metric scale sweep and write its table "
                         "(slow; feeds no registry value).")
    ap.add_argument("--ladder-km", type=float, nargs="+",
                    default=[12, 10, 8, 6, 4, 2, 1, 0.5, 0.25])
    ap.add_argument("--selftest", action="store_true",
                    help="check the sweep's forest against components worked out in the test, then exit")
    ap.add_argument("--selftest-sample", type=int, default=None,
                    help="with --selftest, also check it against the pairwise sweep on N archive vignettes")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest(args.selftest_sample) else 1)

    t0 = time.perf_counter()
    clean_path = M.resolve_clean(None)
    arch = M.load_clean_archive(clean_path)
    lat = arch["lat"].to_numpy()
    lon = arch["lon"].to_numpy()
    n_vig = int(lat.size)
    print(f"[clean] {n_vig:,} ocean vignettes; snap {args.snap_deg} deg "
          f"(~{args.snap_deg * 111:.0f} km at equator)")

    spot_label, spot_lat, spot_lon, cnt = recover_spots(lat, lon, args.snap_deg)
    n_spots = int(spot_lat.size)
    nn = nn_spacing_km(spot_lat, spot_lon)
    p95, std, _ = within_spot_spread_km(lat, lon, spot_label, spot_lat, spot_lon)
    if nn.size == 0 or p95.size == 0:
        sys.exit("too few spots to characterise (need >=2 spots with >=3 members)")

    within_p95_med = float(np.median(p95))
    nn_med = float(np.median(nn))
    nn_p05 = float(np.percentile(nn, 5))
    nn_p95 = float(np.percentile(nn, 95))
    frac50 = float((nn < NEIGHBOUR_KM).mean())

    print(f"  recovered spots                 : {n_spots:,}")
    print(f"  within-spot p95 radius (median) : {within_p95_med:.3f} km")
    print(f"  spot NN spacing (median)        : {nn_med:.2f} km  (p05 {nn_p05:.2f}, p95 {nn_p95:.2f})")
    print(f"  spots with neighbour < {NEIGHBOUR_KM:.0f} km     : {100 * frac50:.1f}%")

    clean_sha = M.sha256_of_gz_content(clean_path)
    write_nn_hist(nn, clean_sha)
    if args.sweep:
        run_sweep(lat, lon, args.ladder_km, clean_sha)

    stats = {
        "acq_within_spot_p95_radius_km": f"{within_p95_med:.3f}",
        "acq_spot_nn_spacing_median_km": f"{nn_med:.2f}",
        "acq_spot_nn_spacing_p05_km": f"{nn_p05:.2f}",
        "acq_spot_nn_spacing_p95_km": f"{nn_p95:.2f}",
        "acq_spot_frac_neighbour_within_50km": f"{frac50:.4f}",
        "acq_n_spots": n_spots,
        "acq_n_vignettes": n_vig,
        "acq_snap_deg": f"{args.snap_deg:g}",
        "input_clean_sha256": clean_sha,
    }
    OUTDIR.mkdir(parents=True, exist_ok=True)
    with SIDECAR.open("w") as f:
        f.write("metric,value\n")
        for k, v in stats.items():
            f.write(f"{k},{v}\n")
    print(f"  sidecar -> {SIDECAR.relative_to(ROOT)}  ({len(stats)} metrics, "
          f"{time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
