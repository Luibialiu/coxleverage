"""Low-exposure support boundary starting at the 5th percentile (P5-LESB).

Starting at the 5th percentile, the counterfactual percentile moves up the exposure distribution of the analysis
sample until the risk sets carry enough information for a reference-group comparison at a stated precision.

For a candidate percentile ``p`` with concentration ``c_p``, the reference group is ``R_p = {x <= c_p}``. With
``q_p(t)`` the share of the risk set at death time ``t`` that belongs to ``R_p``, the Fisher information of the
contrast ``R_p`` versus the rest at a hazard ratio of 1 is ``I_p = sum_t d(t) q_p(t) (1 - q_p(t))``.
The percentile is supported when ``I_p >= (t(0.975, G_p - 1) / ln M)^2``, where ``G_p`` is the effective number of
locations (counties) of the reference-group members' contributions and ``M`` the precision target: the 95% confidence interval of the
reference-group hazard ratio, evaluated at a hazard ratio of 1, extends no more than a factor ``M`` on either side.
The minimum supported percentile is the smallest grid percentile at which the criterion holds there and at every
higher grid percentile. The criterion uses exposure, risk-set structure and event times only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional

import numpy as np
import pandas as pd
from scipy import stats

from ._core import RiskSets, as_arrays, as_exposure, as_site, grid_interval, min_persistent, trim_mask

__all__ = ["Z975", "reference_information", "required_information", "support_profile", "SupportProfile",
           "minimum_supported_percentile", "lesb", "location_bootstrap", "brute_information"]

Z975 = 1.959963984540054
DEFAULT_GRID = tuple(range(5, 21))
DEFAULT_TARGETS = (1.20, 1.25, 1.30, 1.40, 1.50)


def reference_information(E: RiskSets, R, site, want_all=False):
    """Information of the reference-group contrast at a hazard ratio of 1 on the risk sets ``E``.

    Returns ``I`` (information), ``E`` (null-model expected deaths in the reference group), ``qmax`` (largest
    share of a risk set in the reference group), ``G`` (effective number of locations, computed from the
    contributions of reference-group members summed by location) and ``Ii`` (those per-participant contributions). With ``want_all`` also
    ``Ij`` (contributions of non-members); ``Ii.sum() + Ij.sum() == I``.
    """
    R = np.asarray(R, bool)
    site = as_site(site, R.size)
    I = Eexp = 0.0
    qmax = 0.0
    Ii = np.zeros(R.size)
    Ij = np.zeros(R.size) if want_all else None
    for B in E.blocks:
        m, t = B["m"], B["t"]
        if t.size == 0:
            continue
        n = E.rs(B, np.ones(m.size))
        q = E.rs(B, R[m].astype(float)) / n
        I += float((B["dt"] * q * (1 - q)).sum())
        Eexp += float((B["dt"] * q).sum())
        qmax = max(qmax, float(q.max()))
        dL = B["dt"] / n
        a = np.searchsorted(t, E.en[m], "right")
        b_ = np.searchsorted(t, E.ex[m], "right")
        H1 = np.r_[0.0, np.cumsum(dL * (1 - q) ** 2)]
        Ii[m] = np.where(R[m], H1[b_] - H1[a], 0.0)
        if want_all:
            H0 = np.r_[0.0, np.cumsum(dL * q ** 2)]
            Ij[m] = np.where(R[m], 0.0, H0[b_] - H0[a])
    s = pd.Series(Ii[R]).groupby(site[R]).sum()
    s = s[s > 0]
    G = float(s.sum() ** 2 / (s ** 2).sum()) if len(s) else 0.0
    out = dict(I=I, E=Eexp, qmax=qmax, G=G, Ii=Ii)
    if want_all:
        out["Ij"] = Ij
    return out


def required_information(G, M, critical="t"):
    """Information needed for a 95% confidence interval within a factor ``M`` on either side.

    ``critical="t"`` uses ``t(0.975, G - 1)`` (infinite requirement when ``G < 2``); ``critical="normal"`` uses
    1.96 regardless of ``G``.
    """
    if critical == "normal":
        return float((Z975 / math.log(M)) ** 2)
    if critical != "t":
        raise ValueError("critical must be 't' or 'normal'")
    if not np.isfinite(G) or G < 2:
        return float("inf")
    return float((stats.t.ppf(0.975, G - 1.0) / math.log(M)) ** 2)


@dataclass
class SupportProfile:
    """Result of :func:`support_profile`."""

    table: pd.DataFrame
    minimum: Dict[float, Optional[int]]
    minimum_normal: Dict[float, Optional[int]]
    grid: tuple
    targets: tuple
    extra: Dict = field(default_factory=dict)

    def interval(self, M=1.25, critical="t"):
        """Interval on the integer grid that contains the exact minimum supported percentile."""
        p = (self.minimum if critical == "t" else self.minimum_normal)[M]
        return grid_interval(p, list(self.grid))

    def __repr__(self):
        return f"SupportProfile(minimum={self.minimum}, grid={self.grid[0]}..{self.grid[-1]})"


def support_profile(x, entry, exit, event, strata=None, *, site, mask=None, grid=DEFAULT_GRID,
                    targets=DEFAULT_TARGETS):
    """Reference-group information, effective number of locations and support criterion for each percentile.

    ``mask`` is the analysis sample (for example the full cohort after 3% trimming at each end); percentiles are
    those of ``x`` within ``mask``. Returns a :class:`SupportProfile` whose table has one row per percentile with
    ``concentration``, ``n_reference``, ``expected_deaths``, ``information``, ``eff_locations``, ``qmax`` and, for
    each precision target ``M``, ``required_M`` and ``supported_M`` (t critical value) and the normal versions.
    """
    en, ex, d, st = as_arrays(entry, exit, event, strata)
    x = as_exposure(x)
    mask = np.ones(x.size, bool) if mask is None else np.asarray(mask, bool)
    E = RiskSets(en, ex, d, st, mask)
    xs = x[mask]
    rows = []
    passes = {M: {} for M in targets}
    passes_z = {M: {} for M in targets}
    for p in grid:
        c = float(np.quantile(xs, p / 100))
        R = mask & (x <= c)
        r = reference_information(E, R, site)
        row = dict(percentile=p, concentration=c, n_reference=int(R.sum()), share=float(R.sum() / mask.sum()),
                   expected_deaths=r["E"], information=r["I"], eff_locations=r["G"], qmax=r["qmax"])
        for M in targets:
            req = required_information(r["G"], M)
            req_z = required_information(r["G"], M, "normal")
            row[f"required_{M:.2f}"] = req
            row[f"supported_{M:.2f}"] = r["I"] >= req
            row[f"required_normal_{M:.2f}"] = req_z
            row[f"supported_normal_{M:.2f}"] = r["I"] >= req_z
            passes[M][p] = r["I"] >= req
            passes_z[M][p] = r["I"] >= req_z
        rows.append(row)
    return SupportProfile(table=pd.DataFrame(rows), minimum={M: min_persistent(passes[M]) for M in targets},
                          minimum_normal={M: min_persistent(passes_z[M]) for M in targets}, grid=tuple(grid),
                          targets=tuple(targets))


def minimum_supported_percentile(x, entry, exit, event, strata=None, *, site, mask=None, M=1.25,
                                 grid=DEFAULT_GRID, critical="t"):
    """Minimum supported percentile for one precision target (``None`` if no grid percentile qualifies)."""
    en, ex, d, st = as_arrays(entry, exit, event, strata)
    x = as_exposure(x)
    mask = np.ones(x.size, bool) if mask is None else np.asarray(mask, bool)
    E = RiskSets(en, ex, d, st, mask)
    xs = x[mask]
    passes = {}
    for p in grid:
        c = float(np.quantile(xs, p / 100))
        r = reference_information(E, mask & (x <= c), site)
        passes[p] = r["I"] >= required_information(r["G"], M, critical)
    return min_persistent(passes)


def lesb(x, entry, exit, event, strata=None, *, site, trim_pct=3.0, M=1.25, grid=DEFAULT_GRID,
         targets=DEFAULT_TARGETS):
    """Convenience wrapper: analysis sample = ``x`` trimmed by ``trim_pct`` at each end, then :func:`support_profile`.

    Returns the :class:`SupportProfile` with ``extra`` holding ``mask``, ``support_based_percentile`` (for ``M``),
    its ``interval`` on the grid and the ``concentration`` at it.
    """
    x = as_exposure(x)
    mask = trim_mask(x, trim_pct)
    targets = tuple(sorted(set(targets) | {M}))
    prof = support_profile(x, entry, exit, event, strata, site=site, mask=mask, grid=grid, targets=targets)
    p = prof.minimum[M]
    conc = None if p is None else float(prof.table.loc[prof.table["percentile"] == p, "concentration"].iloc[0])
    prof.extra.update(mask=mask, M=M, support_based_percentile=p, interval=prof.interval(M), concentration=conc,
                      n=int(mask.sum()), deaths=int(np.asarray(event)[mask].sum()))
    return prof


def location_bootstrap(exposures, entry, exit, event, strata=None, *, site, replicates=500, rng=None,
                       trim_pct=3.0, M=1.25, grid=DEFAULT_GRID, progress=None):
    """Resample locations with replacement and repeat the full selection in each replicate.

    In each replicate the trimming, the analysis sample, the percentiles and the criterion are recomputed.
    ``exposures`` is one array or a mapping name -> array (all share the same resampled locations in a replicate).
    Returns an array (or a dict of arrays) of minimum supported percentiles, ``nan`` for insufficient support.
    """
    single = not isinstance(exposures, Mapping)
    X = {"x": as_exposure(exposures)} if single else {k: as_exposure(v) for k, v in exposures.items()}
    en, ex, d, st = as_arrays(entry, exit, event, strata)
    site = as_site(site, en.size)
    rng = np.random.default_rng(rng)
    sites = np.unique(site)
    members = {s: np.flatnonzero(site == s) for s in sites}
    res = {k: [] for k in X}
    for r in range(replicates):
        draw = rng.choice(sites, size=sites.size, replace=True)
        idx = np.concatenate([members[s] for s in draw])
        newsite = np.concatenate([np.full(members[s].size, j) for j, s in enumerate(draw)])
        for k, xk in X.items():
            x = xk[idx]
            lo, hi = np.quantile(x, trim_pct / 100), np.quantile(x, 1 - trim_pct / 100)
            res[k].append(minimum_supported_percentile(x, en[idx], ex[idx], d[idx], st[idx], site=newsite,
                                                       mask=(x >= lo) & (x <= hi), M=M, grid=grid))
        if progress is not None:
            progress(r + 1, replicates)
    out = {k: np.array([np.nan if v is None else v for v in res[k]], float) for k in X}
    return out["x"] if single else out


def brute_information(x, entry, exit, event, strata=None, mask=None, *, c):
    """Reference-group information computed death time by death time (slow; for validation)."""
    en, ex, d, st = as_arrays(entry, exit, event, strata)
    x = as_exposure(x)
    mask = np.ones(x.size, bool) if mask is None else np.asarray(mask, bool)
    I = 0.0
    for g in np.unique(st[mask]):
        m = mask & (st == g)
        tt, cnt = np.unique(ex[m & (d == 1)], return_counts=True)
        enm, exm, ref = en[m], ex[m], x[m] <= c
        for t, k in zip(tt, cnt):
            at = (enm < t) & (exm >= t)
            n = at.sum()
            q = (at & ref).sum() / n
            I += k * q * (1 - q)
    return I
