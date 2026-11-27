#!/usr/bin/env python3
"""The seasonal cycle and the robust-finding test, with uncertainty and consistency.

The band estimator, config [robust] band_estimator:

  cell_fixed_weights (the baseline): the cycle is estimated within cells, and the cells are combined with
      weights fixed for the whole span. A cell's rate in a year-month is its positives over its
      effective acquisitions, sub-swaths and pass directions pooled. Its weight is its share of the
      group's acquisitions over the span (band_weights, chosen with the filling below). A cell with no effective
      acquisition in a year-month is absent from it. The year-month's value is then the weighted mean
      of the present cells, scaled by the group's span rate over the present cells' span rates: an
      absent cell takes the present cells' relative level, so neither the mix nor the gaps can move
      the weights. With every cell present it is the plain fixed-weight mean.
  exposure_weighted (reported for comparison only): positives over effective acquisitions
      over the whole group-year-month. Its weights follow where and in what wind WV images, and on
      flat occurrence it cycles.

Both read stratum-adjusted exposure: sub-swath and pass direction enter as effects, estimated
within each cell's month, and no cell-year-month is dropped for a missing stratum
(stratum_effects).

The cycle is the mean over years per calendar month. The statistic is the annual amplitude: half the
peak-to-trough range of the fitted annual harmonic over its mean. Two forms of the
test, both always run:

  shuffle: the amplitude against the amplitudes obtained with each July-to-June year's
      months shuffled among themselves. A band passes when its amplitude exceeds the given
      percentile of that null. Robust: at least one tropical and one extratropical band pass.
  harmonic_rotation (with cell effects): per band, a Poisson model of the
      cell x sub-swath x pass x year-month counts with the sum of d as exposure; cell, stratum and
      July-to-June year effects, a linear trend, annual and semiannual harmonics. The cell effects
      are conditioned out: within a cell the counts are multinomial given their total, and for a
      Poisson model that gives the same estimates as one parameter per cell. The statistic is the
      Wald statistic of the annual pair. Null: each year's twelve months rotated by its own random
      lag. Holm across the bands. Robust: a northern and a southern extratropical band significant,
      in antiphase.

    python analysis/seasonal/robust.py --selftest
    python analysis/seasonal/robust.py --run-dir runs/<run>
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
import detectability as det  # noqa: E402
import occurrence as occ  # noqa: E402
import variants as var  # noqa: E402

STRATA = ["subswath", "pass_direction"]
CELL = "band_cell"
W = 2 * np.pi / 12
ESTIMATORS = ("cell_fixed_weights", "exposure_weighted")
# Rotation draws are fitted in chunks so one chunk's draws x rows arrays stay near this many floats (~200 MB)
CHUNK_FLOATS = 2.5e7


def jj_year(cal_year, cal_month, first_july):
    return np.asarray(cal_year) - first_july + (np.asarray(cal_month) >= 7)


def cell_id(lat, lon, deg):
    # south-west corner, as detectability.prepare; 5 divides the 15-degree band edges, so no cell
    # straddles two bands
    return np.floor(np.asarray(lat) / deg).astype(int) * 1000 + np.floor(np.asarray(lon) / deg).astype(int)


def estimator_of(cfg, estimator=None):
    e = estimator or cfg["robust"]["band_estimator"]
    if e not in ESTIMATORS:
        raise ValueError(f"unknown band estimator {e}")
    return e


# --- rates and the cycle ---------------------------------------------------------------------------

def stratum_effects(df, d, cfg, pos="human_positive", extra=None):
    """Sub-swath and pass direction enter as effects. Per
    band, a Poisson model of the counts per cell x year-month x stratum, with one effect per
    cell-year-month, conditioned out, and one per stratum. The strata are compared only within a
    cell's month, so neither the cycle, the years nor the places can enter their effects. Returns
    each vignette's factor exp(effect), scaled so that the strata of its band average 1, and the count of band strata without a positive.
    Such a stratum has the limit factor 0: its acquisitions carry no exposure."""
    if cfg["robust"]["band_combination"] != "stratum_effects":
        raise ValueError(f"unknown band combination {cfg['robust']['band_combination']}")
    stratum = (df["subswath"].astype(str) + "/" + df["pass_direction"].astype(str)).to_numpy()
    t = (pd.DataFrame({"band": df["band"].to_numpy(), "cell": cell_id(df["lat"], df["lon"], cfg["robust"]["band_cell_deg"]),
                       "y": df["cal_year"].to_numpy(), "m": df["cal_month"].to_numpy(), "s": stratum,
                       "k": df[pos].to_numpy(float) + (0.0 if extra is None else extra), "e": d})
         .groupby(["band", "cell", "y", "m", "s"], observed=True)[["k", "e"]].sum().reset_index())
    tables, empty = [], 0
    for band, g in t.groupby("band", observed=True):
        strata = sorted(g["s"].unique())
        tot = g.groupby("s")["k"].sum()
        live = [s for s in strata if tot[s] > 0]
        f = pd.Series(0.0, index=strata)
        if not live:
            # nothing to compare: the band reads 0 in every stratum whatever its factors
            f[:] = 1.0
        elif len(live) == 1:
            f[live] = 1.0
        else:
            gl = g[g["s"].isin(live) & (g["e"] > 0)]
            gl = gl[gl.groupby(["cell", "y", "m"])["k"].transform("sum") > 0]
            gl = gl.sort_values(["cell", "y", "m", "s"], kind="stable")
            key = gl[["cell", "y", "m"]].to_numpy()
            starts = np.flatnonzero(np.r_[True, (key[1:] != key[:-1]).any(axis=1)])
            F = (gl["s"].to_numpy()[:, None] == np.array(live[1:])[None, :]).astype(float)
            try:
                b, _ = cond_poisson_fit(F, np.zeros((1, 1, 0)), np.zeros(len(gl), int), gl["k"].to_numpy(float),
                                        np.log(gl["e"].to_numpy(float)), starts)
            except (np.linalg.LinAlgError, FloatingPointError, RuntimeError) as e:
                # separation: where the strata meet, one holds every positive, so an effect has
                # no finite estimate.
                raise ValueError(f"band {band}: the stratum effects have no finite maximum among {live} "
                                 f"({type(e).__name__}); the strata with positives share too few cell-year-months") from e
            f[live] = np.exp(np.r_[0.0, b[0]])
        empty += len(strata) - len(live) if live else 0
        tables.append(pd.DataFrame({"band": band, "s": strata, "f": (f / f.mean()).to_numpy()}))
    ft = pd.concat(tables, ignore_index=True)
    f = pd.DataFrame({"band": df["band"].to_numpy(), "s": stratum}).merge(ft, on=["band", "s"], how="left")["f"]
    if f.isna().any():
        raise ValueError("a vignette has no stratum factor")
    return f.to_numpy(), empty


def stratum_rates(df, d, cfg, pos="human_positive", group="band", extra=None, factors=None):
    """Rate per group x cell x sub-swath x pass direction x year-month: the finest level either
    estimator reads. The effective acquisitions are stratum-adjusted (stratum_effects), so the
    `effective` column is the sum of d times the stratum factor. Rows without effective acquisitions
    stay in, with no rate, so a cell's weight counts every acquisition it had; the count of them is
    returned, and the count of band strata without a positive is in attrs."""
    # factors: (per-vignette factor, strata without positives) fitted on a larger panel, for a subset
    # chosen by its positives (centers, timing cells), whose own fit would select on the outcome
    f, empty = stratum_effects(df, d, cfg, pos, extra) if factors is None else factors
    if len(f) != len(df):
        raise ValueError("the stratum factors do not cover the panel row for row")
    cells = cell_id(df["lat"], df["lon"], cfg["robust"]["band_cell_deg"])
    sub = df[[group, *STRATA, "cal_month", occ.YEAR, pos]].assign(**{CELL: cells})
    t, no_rate = occ.year_month_rates(sub, np.asarray(d) * f, pos=pos, unit=[group, CELL] + STRATA + ["cal_month"],
                                      extra=extra, keep_empty=True)
    t.attrs["band_strata_without_positives"] = empty
    return t, no_rate


def combine(rates, cfg, group="band", estimator=None):
    """A group's rate per year-month under the band estimator. Returns the table and the count of
    group-year-months dropped (exposure_weighted: without every stratum; cell_fixed_weights: no
    present cell with a span rate above zero)."""
    if estimator_of(cfg, estimator) == "exposure_weighted":
        t, dropped = combine_strata(rates, cfg, group)
    else:
        t, dropped = combine_cells(rates, cfg, group)
    t["jj_year"] = jj_year(t["cal_year"], t["cal_month"], cfg["years"]["first_july"])
    return t, dropped


def combine_strata(rates, cfg, group):
    """Positives over stratum-adjusted effective acquisitions, every cell and stratum of the
    group-year-month together. No year-month is dropped for a missing stratum; one with
    no effective acquisition has no rate and is counted."""
    t = rates.groupby([group, "cal_year", "cal_month"], observed=True)[["positives", "effective"]].sum().reset_index()
    empty = t["effective"] <= 0
    t = t[~empty].reset_index(drop=True)
    t["rate"] = t["positives"] / t["effective"]
    return t, int(empty.sum())


def cell_weights(rates, cfg, group):
    """Per group and cell over the whole span: acquisitions, positives, effective acquisitions, the
    span rate and the weight. A cell that never had an effective acquisition is never present and
    has no span rate; it takes no weight and is counted by the caller."""
    if cfg["robust"]["band_weights"] != "acquisitions":
        raise ValueError(f"unknown band weights {cfg['robust']['band_weights']}")
    if CELL not in rates:
        raise ValueError("the cell estimator needs cell-level rates")
    s = rates.groupby([group, CELL], observed=True)[["n", "positives", "effective"]].sum().reset_index()
    s = s[s["effective"] > 0].copy()
    s["span_rate"] = s["positives"] / s["effective"]
    s["weight"] = s["n"] / s.groupby(group, observed=True)["n"].transform("sum")
    return s


def combine_cells(rates, cfg, group):
    w = cell_weights(rates, cfg, group)
    full = (w["weight"] * w["span_rate"]).groupby(w[group]).sum()
    cy = (rates[rates["effective"] > 0].groupby([group, CELL, "cal_year", "cal_month"], observed=True)
          [["positives", "effective"]].sum().reset_index()
          .merge(w[[group, CELL, "weight", "span_rate"]], on=[group, CELL], validate="many_to_one"))
    cy["num"] = cy["weight"] * cy["positives"] / cy["effective"]
    cy["den"] = cy["weight"] * cy["span_rate"]
    t = (cy.groupby([group, "cal_year", "cal_month"], observed=True)
         .agg(num=("num", "sum"), den=("den", "sum"), weight_present=("weight", "sum"), n_cells=(CELL, "size"),
              positives=("positives", "sum"), effective=("effective", "sum")).reset_index())
    t["full"] = t[group].map(full).to_numpy()
    # a group with no positive at all reads 0 wherever it is imaged; otherwise the present cells need
    # a span rate above zero to say where the group stands relative to its mean
    undefined = (t["den"] <= 0) & (t["full"] > 0)
    t = t[~undefined].reset_index(drop=True)
    t["rate"] = np.where(t["full"] > 0, t["num"] * t["full"] / t["den"].where(t["den"] > 0), 0.0)
    return t.drop(columns=["num", "den", "full"]), int(undefined.sum())


def cycle(comb, cfg, group="band"):
    """Mean over years per calendar month, and the fitted annual harmonic per group."""
    summary, short = occ.over_years(comb, cfg, unit=[group, "cal_month"])
    harm = occ.annual_harmonic(summary, cfg, stratum=[group])
    # a group with no positive in any month has mean 0, so its range is NaN
    rng_ = summary.groupby(group)["mean"].agg(lambda x: (x.max() - x.min()) / x.mean() if x.mean() > 0 else np.nan
                                              ).rename("range_over_mean")
    return summary, harm.merge(rng_.reset_index(), on=group, how="left"), short


def year_matrix(comb, group_value, group="band"):
    """Years x 12 matrix of the group's rates (NaN where a year-month is missing), and the years."""
    g = comb[comb[group] == group_value]
    years = np.sort(g["jj_year"].unique())
    Y = np.full((len(years), 12), np.nan)
    Y[np.searchsorted(years, g["jj_year"]), g["cal_month"].to_numpy() - 1] = g["rate"].to_numpy()
    return years, Y


def amplitude_from_matrix(Y, min_years):
    """Batched over leading axes: Y (..., years, 12). Monthly means over years, months with at least
    min_years values, the annual harmonic fitted by least squares: amplitude R/a0 and phase. Every
    matrix in the batch must share one pattern of missing values (the shuffle keeps it)."""
    cnt = (~np.isnan(Y)).sum(axis=-2)
    flat = cnt.reshape(-1, 12)
    if not (flat == flat[0]).all():
        raise ValueError("the batch does not share one missing-value pattern")
    use = flat[0] >= min_years
    if use.sum() < 4:
        return np.full(Y.shape[:-2], np.nan), np.full(Y.shape[:-2], np.nan)
    ybar = np.nanmean(Y[..., use], axis=-2)
    m = np.arange(1, 13)[use]
    X = np.column_stack([np.ones(len(m)), np.cos(W * m), np.sin(W * m)])
    coef = ybar @ np.linalg.pinv(X).T
    a0, a, b = coef[..., 0], coef[..., 1], coef[..., 2]
    ph = (np.arctan2(b, a) / W) % 12
    # a0 = 0: every month kept is zero, and the relative amplitude is undefined (NaN, no warning)
    amp = np.divide(np.hypot(a, b), a0, out=np.full(np.shape(a0), np.nan), where=a0 != 0)
    return amp, np.where(ph > 0, ph, 12.0)


def shuffle_null(Y, n, rng):
    """n copies of Y, each year's observed values permuted among that year's observed months."""
    out = np.repeat(Y[None], n, axis=0)
    for y in range(Y.shape[0]):
        idx = np.flatnonzero(~np.isnan(Y[y]))
        if len(idx) < 2:
            continue
        perm = np.argsort(rng.random((n, len(idx))), axis=1)
        out[:, y, idx] = Y[y, idx][perm]
    return out


def p_upper(obs, null):
    """One-sided permutation p-value, counting the observed value as one draw. Refused (NaN) when the
    observed value or any draw is undefined: such a draw is neither above nor below."""
    null = np.asarray(null, float)
    if not np.isfinite(obs) or not np.isfinite(null).all():
        return np.nan
    return (1 + np.sum(null >= obs)) / (len(null) + 1)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.maximum.accumulate(np.minimum(1.0, (m - np.arange(m)) * p[order]))
    out = np.empty(m)
    out[order] = adj
    return out


# --- the harmonic model with cell effects ----------------------------------------------------------

def _spread(rows, cols, values, shape):
    """The transpose of a sparse rows x cols table, ready to sum each row's value into its column's
    group for a whole batch of draws at once: (T @ x.T).T."""
    return sparse.csr_matrix((values, (rows, cols)), shape=shape).T.tocsr()


def _cond_loglik(beta, k, off, T):
    """The within-cell multinomial log-likelihood per draw, up to a constant:
    sum k eta - sum_c K_c log sum_{i in c} exp(eta_i)."""
    q = T["q"]
    eta = beta[:, :q] @ T["F"].T + np.einsum("ryh,rh->ry", T["Hy"], beta[:, q:])[:, T["yi"]] + off
    m = np.maximum.reduceat(eta, T["starts"], axis=1)
    lse = m + np.log(np.add.reduceat(np.exp(eta - m[:, T["ci"]]), T["starts"], axis=1))
    return eta @ k - lse @ T["K"]


def _cond_terms(beta, k, off, T):
    """Gradient and information of the within-cell multinomial log-likelihood, batched over draws.
    mu is each row's fitted count: the cell's total shared in proportion to exposure x exp(x beta).

    The columns are F, shared by every draw, and the harmonics, which depend only on the row's
    year-month group: Hy[r, y] for draw r. A rotation moves a whole year at once, so every harmonic
    term is a sum of fitted counts over year-months, or over cell x year-month, times a small table.
    The first build carried all 13 columns per draw and row, and spent 26 s a replicate moving them
    through memory; these are the same sums, in another order."""
    q, R = T["q"], len(beta)
    Hy = T["Hy"]
    C, Y = len(T["K"]), Hy.shape[1]
    eta = beta[:, :q] @ T["F"].T + np.einsum("ryh,rh->ry", Hy, beta[:, q:])[:, T["yi"]] + off
    eta = eta - np.maximum.reduceat(eta, T["starts"], axis=1)[:, T["ci"]]
    e = np.exp(eta)
    mu = T["K"][T["ci"]] * e / np.add.reduceat(e, T["starts"], axis=1)[:, T["ci"]]
    res = k - mu
    muT = mu.T
    muY = (T["GyT"] @ muT).T
    grad = np.concatenate([res @ T["F"], np.einsum("ry,ryh->rh", (T["GyT"] @ res.T).T, Hy)], axis=1)
    H = np.empty((R, q + Hy.shape[2], q + Hy.shape[2]))
    H[:, :q, :q] = (mu @ T["FF"]).reshape(R, q, q)
    H[:, q:, :q] = np.einsum("ryh,ryj->rhj", Hy, (T["BFyT"] @ muT).T.reshape(R, Y, q))
    H[:, :q, q:] = H[:, q:, :q].transpose(0, 2, 1)
    H[:, q:, q:] = np.einsum("ry,ryh,ryg->rhg", muY, Hy, Hy)
    # per cell, the fitted counts times each column
    M = np.concatenate([(T["BFT"] @ muT).T.reshape(R, C, q),
                        np.matmul((T["GcyT"] @ muT).T.reshape(R, C, Y), Hy)], axis=2)
    H -= np.matmul((M / T["K"][None, :, None]).transpose(0, 2, 1), M)
    return grad, H


def cond_poisson_fit(F, Hy, yi, k, off, starts, beta0=None, max_iter=100, tol=1e-9):
    """Poisson regression with one effect per cell, the cell effects conditioned out; Newton's method
    on the rest, batched over a leading axis of draws. The columns are F (n, q), shared by the draws,
    and the row's group values Hy[r, yi[n]], from Hy (R, Y, h); neither holds an intercept. Rows
    sorted by cell, starts the first row of each cell, every cell with at least one count. Returns
    beta (R, q + h), F's first, and the information (R, q + h, q + h) at it.

    Each step is halved until the log-likelihood does not fall. Plain Newton overshot on the subset's
    -45to-30: sparse cells leave the year effects and the trend nearly collinear, and 11
    rotations in 1,000 ran |beta| from 17 to 347 in three steps, where the information turned
    singular. The likelihood is concave, so the halving finds the same maximum wherever one exists."""
    R, Y, h = Hy.shape
    n, q = F.shape
    C = len(starts)
    ci = np.repeat(np.arange(C), np.diff(np.r_[starts, n]))
    K = np.add.reduceat(k, starts)
    if (K <= 0).any():
        raise ValueError("a cell without counts carries nothing once its effect is conditioned out")
    rq, jq = np.repeat(np.arange(n), q), np.tile(np.arange(q), n)
    T = {"q": q, "F": F, "Hy": Hy, "yi": yi, "starts": starts, "ci": ci, "K": K,
         "FF": (F[:, :, None] * F[:, None, :]).reshape(n, q * q),
         "GyT": _spread(np.arange(n), yi, np.ones(n), (n, Y)),
         "BFT": _spread(rq, ci[rq] * q + jq, F.ravel(), (n, C * q)),
         "BFyT": _spread(rq, yi[rq] * q + jq, F.ravel(), (n, Y * q)),
         "GcyT": _spread(np.arange(n), ci * Y + yi, np.ones(n), (n, C * Y))}
    beta = np.zeros((R, q + h)) if beta0 is None else np.array(beta0, float)
    ll = _cond_loglik(beta, k, off, T)
    for _ in range(max_iter):
        grad, H = _cond_terms(beta, k, off, T)
        step = np.linalg.solve(H, grad[..., None])[..., 0]
        if not np.isfinite(step).all():
            raise FloatingPointError("Poisson fit diverged")
        if np.abs(step).max() < tol:
            return beta, H
        t = np.ones(R)
        for _ in range(40):
            new = beta + t[:, None] * step
            ll_new = _cond_loglik(new, k, off, T)
            # rounding in a sum of thousands of terms: a fall within 1e-12 of |ll| is no fall
            ok = ll_new >= ll - 1e-12 * np.abs(ll)
            if ok.all():
                break
            t = np.where(ok, t, t / 2)
        else:
            raise RuntimeError("the step halving found no rise in the log-likelihood")
        beta, ll = new, ll_new
    raise RuntimeError(f"Poisson fit did not converge in {max_iter} iterations")


def glm_design(g, cfg):
    """Rows with effective acquisitions, sorted by cell; the fixed columns (strata after the first,
    years after the first, trend in years); the first row of each cell. Cells, strata and years with
    no positive are dropped first: a cell's because conditioning leaves it nothing, a stratum's or
    year's because its effect would go to minus infinity, and with additive effects neither carries
    anything about the harmonics."""
    g = g[g["effective"] > 0]
    keep = ((g.groupby(CELL)["positives"].transform("sum") > 0)
            & (g.groupby(STRATA)["positives"].transform("sum") > 0)
            & (g.groupby("jj_year")["positives"].transform("sum") > 0))
    dropped = int((~keep).sum())
    g = g[keep].sort_values([CELL, "cal_year", "cal_month"] + STRATA, kind="stable").reset_index(drop=True)
    S = pd.get_dummies(g["subswath"].astype(str) + "/" + g["pass_direction"].astype(str)).to_numpy(float)[:, 1:]
    Yd = pd.get_dummies(g["jj_year"]).to_numpy(float)[:, 1:]
    t = ((g["cal_year"] - cfg["years"]["first_july"]) * 12 + g["cal_month"]).to_numpy(float)
    t = (t - t.mean()) / 12
    cells = g[CELL].to_numpy()
    starts = np.flatnonzero(np.r_[True, cells[1:] != cells[:-1]])
    return g, np.column_stack([S, Yd, t]), starts, dropped


def harmonic_columns(month):
    m = np.asarray(month, float)
    return np.stack([np.cos(W * m), np.sin(W * m), np.cos(2 * W * m), np.sin(2 * W * m)], axis=-1)


def wald_annual(A, beta, nfix):
    """beta_h' V_hh^-1 beta_h for the annual pair, V = A^-1, A the information at the fit."""
    V = np.linalg.inv(A)[..., nfix:nfix + 2, nfix:nfix + 2]
    bh = beta[..., nfix:nfix + 2]
    return np.einsum("...i,...ij,...j->...", bh, np.linalg.inv(V), bh)


def glm_amplitude(beta, nfix):
    a, b = beta[..., nfix], beta[..., nfix + 1]
    ph = (np.arctan2(b, a) / W) % 12
    return np.hypot(a, b), np.where(ph > 0, ph, 12.0)


def rotation_test(g, cfg, n, rng):
    """Observed annual amplitude and phase of the model, and the rotation test on the Wald statistic
    of the annual pair. Not on the raw amplitude: the counts keep their exposure when the months are
    rotated, and exposure follows the calendar, so the observed alignment and a rotated one estimate
    the amplitude with different precision."""
    if CELL not in g:
        raise ValueError("the harmonic model needs cell-level rates")
    g, F, starts, dropped = glm_design(g, cfg)
    k, off = g["positives"].to_numpy(float), np.log(g["effective"].to_numpy(float))
    nfix = F.shape[1]
    # the harmonics are a function of the year-month, so the fit takes them per year-month group
    ym, ymi = np.unique(g[["cal_year", "cal_month"]].to_numpy(), axis=0, return_inverse=True)
    ymi = ymi.ravel()
    month_y = ym[:, 1]
    beta, H = cond_poisson_fit(F, harmonic_columns(month_y)[None], ymi, k, off, starts)
    amp, ph = glm_amplitude(beta[0], nfix)
    wald = float(wald_annual(H, beta, nfix)[0])
    years, yi = np.unique(g["jj_year"].to_numpy(), return_inverse=True)
    jj_of_ym = np.zeros(len(ym), int)
    jj_of_ym[ymi] = yi
    lag = rng.integers(0, 12, (n, len(years)))
    b0 = np.r_[beta[0][:nfix], np.zeros(4)]
    chunk = max(1, int(CHUNK_FLOATS // len(k)))
    null = np.empty(n)
    for i in range(0, n, chunk):
        lg = lag[i:i + chunk]
        mrot = (month_y - 1 + lg[:, jj_of_ym]) % 12 + 1
        br, Hr = cond_poisson_fit(F, harmonic_columns(mrot), ymi, k, off, starts,
                                  beta0=np.repeat(b0[None], len(lg), axis=0))
        null[i:i + len(lg)] = wald_annual(Hr, br, nfix)
    return amp, ph, wald, null, dropped


# --- the tests and their verdicts ------------------------------------------------------------------

def robust_tests(rates, cfg, rng, group="band", forms=("shuffle", "harmonic_rotation"), estimator=None):
    """Both forms per group. rates: stratum_rates output. Returns one row per group."""
    r = cfg["robust"]
    n = r["null_draws"]
    comb, _ = combine(rates, cfg, group, estimator)
    rates = rates.assign(jj_year=jj_year(rates["cal_year"], rates["cal_month"], cfg["years"]["first_july"]))
    rows = []
    for gv in sorted(comb[group].unique()):
        row = {group: gv}
        if "shuffle" in forms:
            _, Y = year_matrix(comb, gv, group)
            obs, ph = amplitude_from_matrix(Y, cfg["occurrence"]["min_years_per_month"])
            null, _ = amplitude_from_matrix(shuffle_null(Y, n, rng), cfg["occurrence"]["min_years_per_month"])
            row.update(shuffle_amplitude=obs, shuffle_phase=ph, shuffle_p=p_upper(obs, null),
                       shuffle_q90=np.quantile(null, 0.90), shuffle_q95=np.quantile(null, 0.95),
                       shuffle_null_median=np.median(null), shuffle_null_undefined=int(np.isnan(null).sum()))
        if "harmonic_rotation" in forms:
            amp, ph, wald, null, dropped = rotation_test(rates[rates[group] == gv], cfg, n, rng)
            row.update(glm_amplitude=amp, glm_phase=ph, glm_wald=wald, glm_p=p_upper(wald, null),
                       glm_wald_null_median=np.median(null), glm_rows_dropped=dropped)
        rows.append(row)
    out = pd.DataFrame(rows)
    if "harmonic_rotation" in forms:
        out["glm_p_holm"] = holm(out["glm_p"])
    return out


def verdicts(res, cfg, group="band"):
    """Per group pass flags at both percentiles, and each form's composite verdict."""
    r = cfg["robust"]
    tol = r["phase_tolerance_months"]
    out = {}
    for pct in (90, 95):
        alpha = 1 - pct / 100
        v = {}
        if "shuffle_amplitude" in res:
            ok = res["shuffle_amplitude"] > res[f"shuffle_q{pct}"]
            passed = set(res.loc[ok, group])
            v["shuffle_pass"] = sorted(passed)
            v["shuffle_robust"] = bool(passed & set(r["tropical_bands"])) and bool(
                passed & set(r["north_extratropical_bands"] + r["south_extratropical_bands"]))
        if "glm_amplitude" in res:
            sig = res[res["glm_p_holm"] <= alpha]
            north = sig[sig[group].isin(r["north_extratropical_bands"])]
            south = sig[sig[group].isin(r["south_extratropical_bands"])]
            gaps = [float(occ.phase_gap(a, b)) for a in north["glm_phase"] for b in south["glm_phase"]]
            v["glm_significant"] = sorted(sig[group])
            v["glm_antiphase_gaps"] = gaps
            v["glm_robust"] = any(gp >= 6 - tol for gp in gaps)
        out[pct] = v
    return out


def holds(full, sub, cfg):
    """A subset holds when its amplitude interval at holds_level excludes zero and its phase is
    within phase_tolerance_months of the full estimate. full and sub are annual_harmonic rows."""
    r = cfg["robust"]
    if not np.isfinite(sub.get("amplitude", np.nan)):
        return False
    tm = stats.t.ppf(0.5 + r["holds_level"] / 2, int(sub["min_years"]) - 1)
    return bool(sub["amplitude"] - tm * sub["amplitude_se"] > 0
                and occ.phase_gap(sub["phase"], full["phase"]) <= r["phase_tolerance_months"])


def with_min_years(harm, summary, group="band"):
    return harm.merge(summary.groupby(group)["n_years"].min().rename("min_years").reset_index(), on=group, how="left")


def consistency(comb, cfg, group="band"):
    """Each July-to-June year's cycle against the mean of the other years, per group
    (consistency). A year needs consistency_min_months months."""
    rows = []
    for gv in sorted(comb[group].unique()):
        years, Y = year_matrix(comb, gv, group)
        for i, y in enumerate(years):
            others = np.delete(Y, i, axis=0)
            ok = ~np.isnan(Y[i]) & (~np.isnan(others)).any(axis=0)
            row = {group: gv, "jj_year": int(y), "n_months": int(ok.sum())}
            if ok.sum() >= cfg["robust"]["consistency_min_months"]:
                row["r"] = float(np.corrcoef(Y[i, ok], np.nanmean(others[:, ok], axis=0))[0, 1])
            rows.append(row)
    return pd.DataFrame(rows)


def year_left_out(comb, cfg, group="band"):
    """The cycle without each July-to-June year in turn, and whether it holds against the full one."""
    s, h, _ = cycle(comb, cfg, group)
    full = with_min_years(h, s, group).set_index(group)
    rows = []
    for y in sorted(comb["jj_year"].unique()):
        s2, h2, _ = cycle(comb[comb["jj_year"] != y], cfg, group)
        h2 = with_min_years(h2, s2, group)
        for _, sub in h2.iterrows():
            f = full.loc[sub[group]]
            rows.append({group: sub[group], "left_out": int(y), "n_months": sub["n_months"],
                         "amplitude": sub.get("amplitude"), "phase": sub.get("phase"),
                         "holds": holds(f, sub, cfg)})
    return pd.DataFrame(rows)


def band_annual_mean(comb, cfg, group="band"):
    """Each group's annual mean of corrected occurrence with its t-interval across July-to-June years
    at [robust] annual_mean_level (Fig. 2's zonal profile). A year's annual
    mean is the mean of its twelve monthly rates (the run's band estimator); only years with all twelve
    months enter, since a year missing months would carry the cycle into its mean. The annual mean is
    the mean over those years; the interval is mean +/- t(n - 1) sd / sqrt(n), NaN below two years."""
    level = cfg["robust"]["annual_mean_level"]
    rows = []
    for gv in sorted(comb[group].unique()):
        years, Y = year_matrix(comb, gv, group)
        full = ~np.isnan(Y).any(axis=1)
        v = Y[full].mean(axis=1)
        n = len(v)
        mean = float(v.mean()) if n else np.nan
        half = float(v.std(ddof=1) / np.sqrt(n) * stats.t.ppf(0.5 + level / 2, n - 1)) if n >= 2 else np.nan
        rows.append({group: gv, "n_years": n, "years": ";".join(str(int(y)) for y in years[full]),
                     "years_incomplete": int((~full).sum()), "mean": mean, "half_interval": half,
                     "lower": mean - half, "upper": mean + half, "level": level})
    return pd.DataFrame(rows)


def bootstrap_se(df, cfg, pos, group, rng, estimator=None, factors=None):
    """Spread of each group's amplitude and phase when d is re-estimated on datatake resamples and
    applied to the panel as it is."""
    amps = []
    for w in det.bootstrap_weights(df, cfg["detectability"]["bootstrap_replicates"], rng):
        d = occ.attach_d(df, det.estimate_d(df, cfg, pos=pos, w=w), cfg)
        comb, _ = combine(stratum_rates(df, d, cfg, pos, group, factors=factors)[0], cfg, group, estimator)
        _, h, _ = cycle(comb, cfg, group)
        amps.append(h[[group, "amplitude", "phase"]])
    a = pd.concat(amps)
    return a.groupby(group).agg(amplitude_se_d=("amplitude", "std"),
                                phase_se_d=("phase", lambda x: np.degrees(stats.circstd(np.radians(x * 30))) / 30)
                                ).reset_index()


def band_cycle(df, d, cfg, pos="human_positive", group="band", rng=None, estimator=None, factors=None):
    """The run's cycle per group: the cell-level rates, the combined year-month table, the summary
    and the harmonic (with the d bootstrap when configured)."""
    rates, no_rate = stratum_rates(df, d, cfg, pos, group, factors=factors)
    comb, dropped = combine(rates, cfg, group, estimator)
    s, h, short_years = cycle(comb, cfg, group)
    h = with_min_years(h, s, group)
    if cfg["detectability"]["uncertainty"] == "bootstrap":
        h = h.merge(bootstrap_se(df, cfg, pos, group, rng, estimator, factors), on=group, how="left")
        h["amplitude_se"] = np.hypot(h["amplitude_se"], h["amplitude_se_d"])
        h["phase_se"] = np.hypot(h["phase_se"], h["phase_se_d"])
        tm = stats.t.ppf(0.5 + cfg["occurrence"]["interval_level"] / 2, h["min_years"] - 1)
        h["amplitude_half"], h["phase_half"] = tm * h["amplitude_se"], tm * h["phase_se"]
    elif cfg["detectability"]["uncertainty"] != "fixed":
        raise ValueError(f"unknown d uncertainty {cfg['detectability']['uncertainty']}")
    counts = {"band_estimator": estimator_of(cfg, estimator), "cell_year_months_no_effective": no_rate,
              "band_strata_without_positives": rates.attrs.get("band_strata_without_positives"),
              "group_year_months_dropped": dropped, "group_months_below_min_years": short_years}
    return rates, comb, s, h, counts


# --- self-test -------------------------------------------------------------------------------------

def selftest():
    # the fixtures' years count from July 2021
    cfg = var.apply(c.load_config(), {"years.first_july": 2021})
    fails = []

    def check(name, got, want, tol=None):
        ok = (np.allclose(got, want, atol=tol, rtol=0) if tol else got == want)
        print(f"  {name}: {'PASS' if ok else 'FAIL'}" + ("" if ok else f" (got {got}, want {want})"))
        if not ok:
            fails.append(name)

    # July-to-June years from 2021: May 2021 is 0, July 2021 is 1, June 2022 is 1, October 2025 is 5
    check("jj year", list(jj_year([2021, 2021, 2022, 2025], [5, 7, 6, 10], 2021)), [0, 1, 1, 5])
    # cells: (-24.6, -45.1) -> floor -4.92 = -5, floor -9.02 = -10: -5010
    check("cell id", list(cell_id([-24.6, 0.0, 59.9], [-45.1, 0.0, 179.9], 5)), [-5010, 0, 11035])

    # Exposure-weighted (the comparison), on effective acquisitions already stratum-adjusted. Band B,
    # 2023-03: positives 1+2+3+4 = 10 over 40: 0.25. 2023-04 has three strata, 3 over 30: 0.1, kept
    # (no year-month is dropped for a missing stratum).
    st = [("WV1", "ascending"), ("WV1", "descending"), ("WV2", "ascending"), ("WV2", "descending")]
    rr = pd.DataFrame([dict(band="B", subswath=a, pass_direction=b, cal_year=2023, cal_month=3, rate=0.1 * (i + 1),
                            positives=i + 1, effective=10.0) for i, (a, b) in enumerate(st)]
                      + [dict(band="B", subswath=a, pass_direction=b, cal_year=2023, cal_month=4, rate=0.1,
                              positives=1, effective=10.0) for a, b in st[:3]])
    cb, short = combine(rr, cfg, estimator="exposure_weighted")
    check("exposure-weighted", list(cb["rate"]) + list(cb["positives"]) + list(cb["effective"]) + [short],
          [0.25, 0.1, 10, 3, 40.0, 30.0, 0], tol=1e-12)
    # The same split over two cells: 2023-03's first stratum as 1 positive over 4 + 0 over 6 sums
    # back to 1 over 10; the result is unchanged.
    r2 = rr.assign(**{CELL: 1})
    r2 = pd.concat([r2.iloc[1:], r2.iloc[[0]].assign(effective=4.0), r2.iloc[[0]].assign(positives=0, effective=6.0,
                                                                                      **{CELL: 2})])
    check("exposure-weighted from cells", list(combine(r2, cfg, estimator="exposure_weighted")[0]["rate"]),
          [0.25, 0.1], tol=1e-12)

    # Stratum effects. One cell, three years, WV1 and WV2 ascending, 100 effective each; expected
    # counts c(m) = 1 + 0.5 cos(2 pi (m - 3)/12) for WV1 and 2 c(m) for WV2, and WV2 absent from
    # January to June, so the mix moves through the year. Within each cell-month WV2 is twice WV1:
    # effect log 2, factors (1, 2) / 1.5 = (2/3, 4/3). Adjusted, both strata read 1.5 c(m) / 100,
    # so every month, with WV2 or without, reads 0.015 c(m).
    sv = pd.DataFrame([dict(band="B", lat=1.0, lon=1.0, subswath=sw, pass_direction="ascending", cal_year=y,
                            cal_month=mo, human_positive=mult * (1 + 0.5 * np.cos(W * (mo - 3))))
                       for y in (2022, 2023, 2024) for mo in range(1, 13) for sw, mult in [("WV1", 1), ("WV2", 2)]
                       if not (sw == "WV2" and mo <= 6)])
    fac, empty = stratum_effects(sv, np.full(len(sv), 100.0), cfg)
    check("stratum effects", [fac[0], fac[-1], empty], [2 / 3, 4 / 3, 0], tol=1e-9)
    sr = combine(stratum_rates(sv, np.full(len(sv), 100.0), cfg)[0], cfg)[0].sort_values(["cal_year", "cal_month"])
    check("strata as effects: no step where WV2 enters", list(sr["rate"]),
          list(0.015 * (1 + 0.5 * np.cos(W * (sr["cal_month"].to_numpy() - 3)))), tol=1e-9)
    # A third stratum with no positive takes the limit factor 0; the mean of (1, 2, 0) is 1.
    s0 = pd.concat([sv, sv[sv["subswath"] == "WV1"].assign(pass_direction="descending", human_positive=0.0)])
    fac, empty = stratum_effects(s0, np.full(len(s0), 100.0), cfg)
    check("stratum without positives", sorted(set(np.round(fac, 9))) + [empty], [0.0, 1.0, 2.0, 1])
    # Factors from the band for a subset. WV2 of 2023 alone: refitted, one live stratum, factor 1, so
    # 2 c(m) / 100 = 0.02 c(m); with the band's factor 4/3, 2 c(m) / (100 * 4/3) = 0.015 c(m).
    fb = stratum_effects(sv, np.full(len(sv), 100.0), cfg)
    k2 = ((sv["subswath"] == "WV2") & (sv["cal_year"] == 2023)).to_numpy()
    s2 = sv[k2].reset_index(drop=True)
    cm = 1 + 0.5 * np.cos(W * (s2["cal_month"].to_numpy() - 3))
    own = combine(stratum_rates(s2, np.full(len(s2), 100.0), cfg)[0], cfg)[0].sort_values("cal_month")
    giv = combine(stratum_rates(s2, np.full(len(s2), 100.0), cfg, factors=(fb[0][k2], fb[1]))[0],
                  cfg)[0].sort_values("cal_month")
    check("subset refitted", list(own["rate"]), list(0.02 * cm), tol=1e-9)
    check("subset with the band's factors", list(giv["rate"]), list(0.015 * cm), tol=1e-9)
    # Separation. 2023-01: WV1 2 positives, WV2 none; 2023-02: WV2 3 positives, WV1 absent. WV2 meets
    # WV1 only where it has nothing, so its effect runs to minus infinity: refused.
    sp = pd.DataFrame([dict(band="B", lat=1.0, lon=1.0, subswath=sw, pass_direction="ascending", cal_year=2023,
                            cal_month=mo, human_positive=k) for sw, mo, k in [("WV1", 1, 2.0), ("WV2", 1, 0.0),
                                                                              ("WV2", 2, 3.0)]])
    try:
        stratum_effects(sp, np.full(len(sp), 100.0), cfg)
        sep = "fitted"
    except ValueError as e:
        sep = "no finite maximum" if "no finite maximum" in str(e) else str(e)
    check("separation refused", sep, "no finite maximum")

    # Fixed cell weights. Cell A: 2023-01 50 effective, 2 positives (0.04); 2023-02 100 and 1 (0.01);
    # 2023-03 100 acquisitions, none effective. Span: 300 acquisitions, 3 / 150 = 0.02.
    # Cell C: 2023-01 50 effective, 5 positives (0.1); span 100 acquisitions, rate 0.1.
    # Weights 300/400 = 0.75 and 0.25; group span rate 0.75 * 0.02 + 0.25 * 0.1 = 0.04.
    # 2023-01, both present: 0.75 * 0.04 + 0.25 * 0.1 = 0.055, scaled by 0.04 / 0.04: 0.055.
    # 2023-02, A alone: 0.75 * 0.01 = 0.0075 over 0.75 * 0.02 = 0.015 is 0.5 of its mean: 0.5 * 0.04 = 0.02.
    # 2023-03: no cell present, so no row. Weight present 1.0 and 0.75.
    fx = pd.DataFrame([dict(band="B", **{CELL: cl}, subswath="WV1", pass_direction="ascending", cal_year=2023,
                            cal_month=m, n=n, positives=p, effective=e)
                       for cl, m, n, p, e in [("A", 1, 100, 2, 50.0), ("A", 2, 100, 1, 100.0), ("A", 3, 100, 0, 0.0),
                                              ("C", 1, 100, 5, 50.0)]])
    cf, dropped = combine(fx, cfg, estimator="cell_fixed_weights")
    check("fixed weights", [list(cf["cal_month"]), list(cf["rate"]), list(cf["weight_present"])],
          [[1, 2], [0.055, 0.02], [1.0, 0.75]], tol=1e-12)
    # Centers take the same estimator: the fixture as center 7 reads 0.055 and 0.02 again
    cc, _ = combine(fx.rename(columns={"band": "center_x"}).assign(center_x=7), cfg, group="center_x")
    check("fixed weights for a center", [list(cc["center_x"]), list(cc["rate"])], [[7, 7], [0.055, 0.02]],
          tol=1e-12)
    # An absent cell in miniature: cells flat at 0.01 and 0.5, the second present in month 2 only and
    # with 2 of 202 acquisitions. Its weight is 2/202, and absent from month 1 it is filled at the
    # present cells' level, so both months read the span rate (200 * 0.01 + 2 * 0.5) / 202 = 3/202.
    tiny = pd.DataFrame([dict(band="B", **{CELL: cl}, subswath="WV1", pass_direction="ascending", cal_year=2023,
                              cal_month=m, n=n, positives=p, effective=float(n))
                         for cl, m, n, p in [("big", 1, 100, 1), ("big", 2, 100, 1), ("tiny", 2, 2, 1)]])
    check("a tiny cell entering moves nothing", list(combine(tiny, cfg)[0]["rate"]), [3 / 202, 3 / 202], tol=1e-15)

    # Amplitude from a matrix: three years of 1 + 0.5 cos(2 pi (m - 3)/12): amplitude 0.5, phase 3,
    # the same values occurrence.annual_harmonic gives (its self-test).
    m = np.arange(1, 13)
    Y = np.tile(1 + 0.5 * np.cos(W * (m - 3)), (3, 1))
    a, ph = amplitude_from_matrix(Y, 3)
    check("amplitude from matrix", [float(a), float(ph)], [0.5, 3.0], tol=1e-12)
    # With one year missing in January: January has 2 years < 3 and leaves the fit; the other eleven
    # months still lie on the harmonic, so amplitude 0.5 and phase 3 again.
    Y2 = Y.copy()
    Y2[0, 0] = np.nan
    a, ph = amplitude_from_matrix(Y2, 3)
    check("amplitude, a month short", [float(a), float(ph)], [0.5, 3.0], tol=1e-12)
    # Shuffle: every draw keeps each year's values (sorted rows unchanged) and its gap
    Z = shuffle_null(Y2, 5, np.random.default_rng(1))
    same = all(np.array_equal(np.sort(Z[i, y][~np.isnan(Z[i, y])]), np.sort(Y2[y][~np.isnan(Y2[y])]))
               and np.isnan(Z[i, 0, 0]) for i in range(5) for y in range(3))
    check("shuffle keeps each year's values and gaps", same, True)
    # p-value: observed 0.5 against null 0.1, 0.2, 0.5, 0.6: two draws >= 0.5, p = (1 + 2)/(4 + 1) = 0.6
    check("permutation p", p_upper(0.5, np.array([0.1, 0.2, 0.5, 0.6])), 0.6, tol=1e-12)
    # (1 + 2) / 5 = 0.6 above; one undefined draw refuses the p, as does an undefined observation
    check("permutation p, undefined draw", [np.isnan(p_upper(0.5, np.array([0.1, np.nan, 0.5, 0.6]))),
                                             np.isnan(p_upper(np.nan, np.array([0.1, 0.2])))], [True, True])
    # A year of [0, 0, 5] in months 1-3 and every other year with months 1-2 only, min_years 2: month 3
    # has one year and is left out. Months 1-2 all zero: amplitude 0/0, undefined, as the shuffle can make.
    Yz = np.full((2, 12), np.nan); Yz[:, :2] = 0.0; Yz[0, 2] = 5.0; Yz[:, 3:7] = 0.0
    check("all-zero kept months: undefined", bool(np.isnan(amplitude_from_matrix(Yz, 2)[0])), True)
    # Holm: p = 0.01, 0.04, 0.03, 0.20. Sorted 0.01, 0.03, 0.04, 0.20 times 4, 3, 2, 1: 0.04, 0.09, 0.08,
    # 0.20; running maximum 0.04, 0.09, 0.09, 0.20. In input order: 0.04, 0.09, 0.09, 0.20.
    check("Holm", list(holm([0.01, 0.04, 0.03, 0.20])), [0.04, 0.09, 0.09, 0.20], tol=1e-12)

    # Conditional fit, one cell, two rows, x = (0, 1), counts 2 and 6, equal exposure: the estimate is
    # log(6/2) = 1.0986123, and the information 6 - 6^2/8 = 1.5, so var = 1/1.5 = 1/2 + 1/6, the
    # textbook variance of a log ratio of two counts.
    # Once with x shared (F) and once as a group value (the two rows in groups 0 and 1, valued 0 and
    # 1): the same answer.
    two = (np.array([2.0, 6.0]), np.zeros(2), np.array([0]))
    b, H = cond_poisson_fit(np.array([[0.0], [1.0]]), np.zeros((1, 2, 0)), np.array([0, 1]), *two)
    b2, H2 = cond_poisson_fit(np.zeros((2, 0)), np.array([[[0.0], [1.0]]]), np.array([0, 1]), *two)
    check("conditional fit, two counts", [float(b[0, 0]), float(H[0, 0, 0]), float(b2[0, 0]), float(H2[0, 0, 0])],
          [np.log(3), 1.5, np.log(3), 1.5], tol=1e-10)
    # From beta0 = 10: the log-likelihood is 6b - 8 log(1 + e^b), gradient 6 - 8 sigma(10) = -1.9996,
    # information 8 sigma(1 - sigma) = 3.63e-4, so a full Newton step is -5,507 and lands where the
    # information is 0. Halving the step still reaches log 3.
    b3, _ = cond_poisson_fit(np.array([[0.0], [1.0]]), np.zeros((1, 2, 0)), np.array([0, 1]), *two,
                             beta0=np.array([[10.0]]))
    check("conditional fit from far away", float(b3[0, 0]), np.log(3), tol=1e-10)

    # Conditional fit with no noise: counts set to their expectation under known coefficients. Two
    # cells (log rates -5 and -3), the second imaged in January to June only, so the mix changes
    # through the year; two strata (second +0.5), two years (second +0.2), trend 0.1 per year, annual
    # (0.3, -0.4), semiannual (0.1, 0.05); exposure 1000. The fit must return the coefficients.
    rows = []
    for cl, lam in [("A", -5.0), ("B", -3.0)]:
        for sw in ("WV1", "WV2"):
            for y, yr in [(2022, 2), (2023, 3)]:
                for mo in range(1, 13):
                    if cl == "B" and mo > 6:
                        continue
                    rows.append(dict(**{CELL: cl}, subswath=sw, pass_direction="ascending", jj_year=yr,
                                     cal_year=y if mo >= 7 else y + 1, cal_month=mo, effective=1000.0,
                                     lam=lam, positives=1.0))
    g = pd.DataFrame(rows)
    gg, F, starts, dropped = glm_design(g, cfg)
    # one group per calendar month (two years share each, which the fit does not care about)
    mi = gg["cal_month"].to_numpy() - 1
    Hy = harmonic_columns(np.arange(1, 13))[None]
    beta_true = np.r_[0.5, 0.2, 0.1, 0.3, -0.4, 0.1, 0.05]
    k = 1000.0 * np.exp(gg["lam"].to_numpy() + np.concatenate([F, Hy[0][mi]], axis=1) @ beta_true)
    b, _ = cond_poisson_fit(F, Hy, mi, k, np.log(gg["effective"].to_numpy()), starts)
    check("conditional fit recovers the coefficients", list(b[0]), list(beta_true), tol=1e-8)
    # Its annual amplitude: hypot(0.3, -0.4) = 0.5; phase atan2(-0.4, 0.3) = -0.9273 rad = -1.7710
    # months, wrapped: 10.2290
    amp, ph = glm_amplitude(b[0], F.shape[1])
    check("GLM amplitude and phase", [float(amp), float(ph)], [0.5, 10.2290], tol=1e-4)
    # Flat within each cell, the same changing mix: the annual pair is 0 and so is the amplitude.
    k0 = 1000.0 * np.exp(gg["lam"].to_numpy())
    b0, _ = cond_poisson_fit(F, Hy, mi, k0, np.log(gg["effective"].to_numpy()), starts)
    check("changing mix, flat cells: no cycle", float(glm_amplitude(b0[0], F.shape[1])[0]), 0.0, tol=1e-9)
    # Wald for the annual pair from a given information matrix: A block-diagonal with the annual block
    # diag(60, 60), so V_hh = diag(1/60) and Wald = 60 (0.3^2 + 0.4^2) = 60 * 0.25 = 15
    A = np.diag([5.0, 7.0, 60.0, 60.0, 3.0])
    check("Wald", float(wald_annual(A, np.array([1.0, 2.0, 0.3, -0.4, 0.5]), 2)), 15.0, tol=1e-12)
    # Dropped before the fit: a cell with no positive (C, a copy of A's 48 rows), and a stratum with
    # none (WV3, 2 rows)
    gz = pd.concat([g, g[g[CELL] == "A"].assign(**{CELL: "C", "positives": 0.0}),
                    g.iloc[:2].assign(subswath="WV3", positives=0.0)])
    check("empty cell and stratum dropped", glm_design(gz, cfg)[3], 48 + 2)

    # Verdicts. Shuffle: bands 0to15 (tropical) and 30to45 (extratropical) beat their q90; at q95 only
    # 0to15 does: robust at 90, not at 95.
    res = pd.DataFrame({"band": ["0to15", "30to45", "-45to-30"], "shuffle_amplitude": [0.3, 0.3, 0.1],
                        "shuffle_q90": [0.2, 0.2, 0.2], "shuffle_q95": [0.25, 0.35, 0.25],
                        "glm_amplitude": [0.3, 0.3, 0.3], "glm_phase": [5.0, 7.0, 1.5],
                        "glm_p_holm": [0.5, 0.01, 0.08]})
    v = verdicts(res, cfg)
    check("shuffle verdict 90", (v[90]["shuffle_pass"], v[90]["shuffle_robust"]), (["0to15", "30to45"], True))
    check("shuffle verdict 95", v[95]["shuffle_robust"], False)
    # GLM at 90 (alpha 0.10): 30to45 (N, phase 7) and -45to-30 (S, phase 1.5) significant, gap 5.5 >= 4.5:
    # robust. At 95 (alpha 0.05) -45to-30 is out: not robust.
    check("GLM verdict 90", (v[90]["glm_significant"], v[90]["glm_robust"]), (["-45to-30", "30to45"], True))
    check("GLM verdict 95", v[95]["glm_robust"], False)
    # holds: amplitude 0.3, se 0.1, min_years 5: t(0.95, 4) = 2.1318468, lower 0.3 - 0.2132 > 0;
    # phase 7.5 against 7.0 is within 1.5: holds. Phase 9 is 2 away: does not.
    full = {"phase": 7.0}
    check("holds", holds(full, {"amplitude": 0.3, "amplitude_se": 0.1, "phase": 7.5, "min_years": 5}, cfg), True)
    check("holds, phase off", holds(full, {"amplitude": 0.3, "amplitude_se": 0.1, "phase": 9.0, "min_years": 5}, cfg), False)
    # se 0.15: lower 0.3 - 0.3198 < 0: does not hold
    check("holds, interval reaches zero",
          holds(full, {"amplitude": 0.3, "amplitude_se": 0.15, "phase": 7.0, "min_years": 5}, cfg), False)

    # Consistency: year 0 = 1 + cos, years 1 and 2 = 2 + 2 cos (same shape): r = 1 for every year
    cmb = pd.DataFrame([dict(band="B", jj_year=y, cal_month=mo, rate=(1 + (y > 0)) * (1 + np.cos(W * mo)))
                        for y in range(3) for mo in range(1, 13)])
    cs = consistency(cmb, cfg)
    check("consistency", list(np.round(cs["r"], 12)), [1.0, 1.0, 1.0])

    # Band annual mean: years 1 to 3 complete at y (1 + 0.5 cos), whose twelve months average y; year 4
    # holds ten months and is left out. Mean 2, sd 1, n 3: half = t(0.95, 2) / sqrt(3)
    # = 2.9199856 x 0.5773503 = 1.6858545 at the 90% level.
    bm = pd.DataFrame([dict(band="B", jj_year=y, cal_month=mo, rate=y * (1 + 0.5 * np.cos(W * mo)))
                       for y in range(1, 5) for mo in range(1, 13) if not (y == 4 and mo in (4, 5))])
    am = band_annual_mean(bm, var.apply(cfg, {"robust.annual_mean_level": 0.90})).iloc[0]
    check("band annual mean: years, left out", (am["n_years"], am["years"], am["years_incomplete"]), (3, "1;2;3", 1))
    check("band annual mean and interval", [am["mean"], am["half_interval"], am["lower"], am["upper"]],
          [2.0, 1.6858545, 0.3141455, 3.6858545], tol=1e-6)

    print(f"=== {'all passed' if not fails else str(len(fails)) + ' failed: ' + ', '.join(fails)} ===")
    return not fails


# --- the stage -------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run-dir", type=Path)
    # more draws only shrink the Monte Carlo error of p; the test is the config's
    ap.add_argument("--null-draws", type=int, help="override [robust] null_draws for this run")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.run_dir is None:
        sys.exit("refusing: --run-dir is required")
    cfg = c.load_config()
    if a.null_draws is not None:
        if a.null_draws < 1:
            sys.exit("refusing: --null-draws must be positive")
        cfg = var.apply(cfg, {"robust.null_draws": a.null_draws})
    panel_path = a.run_dir / "panel" / "analysis_panel.csv.gz"
    d_path = a.run_dir / "detectability" / "detectability.csv"
    centers_path = a.run_dir / "centers" / "vignette_center.csv.gz"
    c.require(panel_path, d_path, centers_path)
    t0, tick = c.utc_now(), time.time()
    out = a.run_dir / "robust"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg["robust"]["seed"])

    panel = pd.read_csv(panel_path, dtype={"esa_id": str, "date": str, "ym": str})
    cfg = var.resolve_years(cfg, panel)
    df, sel = var.select_panel(panel, cfg)
    del panel
    df = det.prepare(df, cfg)
    d = occ.attach_d(df, pd.read_csv(d_path), cfg)
    rates, comb, s, h, counts = band_cycle(df, d, cfg, rng=rng)
    res = robust_tests(rates, cfg, rng)
    v = verdicts(res, cfg)
    s.to_csv(out / "band_cycle.csv", index=False)
    comb.to_csv(out / "band_year_month.csv", index=False)
    h.to_csv(out / "band_harmonic.csv", index=False)
    res.to_csv(out / "band_tests.csv", index=False)
    cell_weights(rates, cfg, "band").to_csv(out / "band_cell_weights.csv", index=False)
    consistency(comb, cfg).to_csv(out / "band_consistency.csv", index=False)
    year_left_out(comb, cfg).to_csv(out / "band_year_left_out.csv", index=False)
    # Fig. 2's zonal profile
    bam = band_annual_mean(comb, cfg)
    bam.to_csv(out / "band_annual_mean.csv", index=False)
    # the exposure-weighted band rate, reported beside the baseline and never tested
    cmp_comb, cmp_dropped = combine(rates, cfg, estimator="exposure_weighted")
    cmp_s, cmp_h, _ = cycle(cmp_comb, cfg)
    cmp_s.to_csv(out / "band_cycle_exposure_weighted.csv", index=False)
    cmp_h.to_csv(out / "band_harmonic_exposure_weighted.csv", index=False)

    # Centers: every rule, report only. The band
    # estimator applies to centers: the cycle within the center's 5-degree cells,
    # combined with fixed weights. The exposure-weighted rate is written beside it, as for the bands.
    vc = pd.read_csv(centers_path, dtype={"esa_id": str})
    if len(vc) != len(pd.read_csv(panel_path, usecols=["esa_id"])):
        raise ValueError("the centers file does not cover the panel row for row")
    # the band factors of the whole panel: centers are chosen by their positives
    fac_all = stratum_effects(df, d, cfg)
    df = df.merge(vc, on="esa_id", how="left", validate="one_to_one")
    cres = {}
    for rule in [col for col in vc.columns if col.startswith("center_")]:
        keep = df[rule].notna().to_numpy()
        sub = df[keep].reset_index(drop=True)
        sub[rule] = sub[rule].astype(int)
        dd = occ.attach_d(sub, pd.read_csv(d_path), cfg)
        r2, cb2, s2, h2, n2 = band_cycle(sub, dd, cfg, group=rule, rng=rng, factors=(fac_all[0][keep], fac_all[1]))
        t2 = robust_tests(r2, cfg, rng, group=rule, forms=("shuffle",))
        s2.to_csv(out / f"{rule}_cycle.csv", index=False)
        h2.merge(t2, on=rule, how="left").to_csv(out / f"{rule}_harmonic_tests.csv", index=False)
        cb2.to_csv(out / f"{rule}_year_month.csv", index=False)
        cell_weights(r2, cfg, rule).to_csv(out / f"{rule}_cell_weights.csv", index=False)
        cmp2, _ = combine(r2, cfg, rule, "exposure_weighted")
        cs2, ch2, _ = cycle(cmp2, cfg, rule)
        cs2.to_csv(out / f"{rule}_cycle_exposure_weighted.csv", index=False)
        ch2.to_csv(out / f"{rule}_harmonic_exposure_weighted.csv", index=False)
        cres[rule] = {"centers": int(sub[rule].nunique()), "with_harmonic": int(h2["amplitude"].notna().sum()), **n2}

    (out / "verdicts.json").write_text(json.dumps({"gate_form": cfg["robust"]["gate_form"],
                                                   "percentile": cfg["robust"]["percentile"],
                                                   "band_estimator": counts["band_estimator"],
                                                   "verdicts": v, "centers": cres}, indent=2, default=float) + "\n")
    # the registry reads these: years behind each band's calendar months, and per center rule
    # the centers, those with a harmonic and the center-months below the years rule
    per_rule = {f"{rule}_{k}": v for rule, r in cres.items() for k, v in r.items()
                if k in ("centers", "with_harmonic", "group_months_below_min_years", "group_year_months_dropped")}
    counts = {**sel, **counts, "comparison_year_months_dropped": cmp_dropped, "n_panel": len(df), "bands": len(h),
              "null_draws": cfg["robust"]["null_draws"],
              "band_years_per_month_min": int(s["n_years"].min()),
              "band_years_per_month_max": int(s["n_years"].max()),
              "band_annual_mean_years_min": int(bam["n_years"].min()),
              "band_annual_mean_years_max": int(bam["n_years"].max()), **per_rule}
    c.write_provenance(out / "robust.provenance.csv", {"panel": panel_path, "detectability": d_path,
                                                       "centers": centers_path}, counts, t0)
    print(res.to_string(index=False))
    print(json.dumps(v, indent=1, default=float))
    print(f"=== done, {time.time() - tick:.0f}s ===")


if __name__ == "__main__":
    main()
