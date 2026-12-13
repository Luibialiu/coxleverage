"""Shared machinery: risk sets on an age time scale with left truncation, strata and Breslow ties.

All quantities in this package are functions of the score and information of a Cox partial likelihood evaluated
at a fixed coefficient (usually a hazard ratio of 1). No model is fitted anywhere in the package.
"""
from __future__ import annotations

from typing import Dict, Hashable, Iterable, Optional

import numpy as np
import pandas as pd

__all__ = ["RiskSets", "as_arrays", "as_exposure", "as_site", "trim_mask", "effective_number", "min_persistent", "grid_interval"]


def as_arrays(entry, exit, event, strata=None):
    """Validate and convert the survival data to numpy arrays.

    Parameters
    ----------
    entry : array-like of float
        Age (or time) at entry; participants are at risk from just after ``entry``.
    exit : array-like of float
        Age (or time) at death or censoring; must be greater than ``entry``.
    event : array-like of int
        1 for death, 0 for censoring.
    strata : array-like, optional
        Stratum label of each participant (for example sex). One stratum if omitted. Strata are coded in order of
        first appearance (as ``pandas.factorize``); the order matters only for the random streams of simulations.
    """
    en = np.asarray(entry, dtype=float)
    ex = np.asarray(exit, dtype=float)
    d = np.asarray(event).astype(int)
    if not (en.shape == ex.shape == d.shape) or en.ndim != 1:
        raise ValueError("entry, exit and event must be one-dimensional arrays of equal length")
    if np.any(~np.isfinite(en)) or np.any(~np.isfinite(ex)):
        raise ValueError("entry and exit must be finite")
    if np.any(ex <= en):
        raise ValueError("exit must be greater than entry for every participant")
    if not np.isin(d, (0, 1)).all():
        raise ValueError("event must be 0 or 1")
    if strata is None:
        st = np.zeros(en.size, dtype=int)
    else:
        st_raw = np.asarray(strata)
        if st_raw.shape != en.shape:
            raise ValueError("strata must have the same length as entry")
        st, _ = pd.factorize(st_raw)
        if np.any(st < 0):
            raise ValueError("strata must not contain missing values")
    return en, ex, d, st


def as_site(site, n=None):
    """Location labels as an array; must not contain missing values."""
    s = np.asarray(site)
    if s.ndim != 1 or (n is not None and s.size != n):
        raise ValueError("site must be a one-dimensional array with one value per participant")
    if pd.isna(s).any():
        raise ValueError("site contains missing values")
    return s


def as_exposure(x, n=None):
    """Exposure as a float array; must be finite (and of length ``n`` if given)."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or (n is not None and x.size != n):
        raise ValueError("exposure must be a one-dimensional array with one value per participant")
    if not np.all(np.isfinite(x)):
        raise ValueError("exposure contains missing or infinite values; remove or impute them first")
    return x


class RiskSets:
    """Risk sets at the distinct death times of each stratum.

    A participant with entry ``en`` and exit ``ex`` is at risk at time ``t`` when ``en < t <= ex``
    (left truncation at entry). Ties are handled with the Breslow convention.

    Parameters
    ----------
    entry, exit, event, strata : numpy arrays (see :func:`as_arrays`).
    mask : boolean array, optional
        Participants included (for example the sample retained after trimming). All if omitted.
    """

    def __init__(self, entry, exit, event, strata, mask=None):
        en, ex, d, st = entry, exit, event, strata
        self.en, self.ex = en, ex
        if mask is None:
            mask = np.ones(en.size, dtype=bool)
        self.blocks = []
        idx = np.flatnonzero(mask)
        for g in np.unique(st[idx]):
            m = idx[st[idx] == g]
            dead = d[m] == 1
            t = np.unique(ex[m][dead])
            oex, oen = np.argsort(ex[m], kind="stable"), np.argsort(en[m], kind="stable")
            self.blocks.append(dict(
                stratum=g, m=m, t=t, oex=oex, oen=oen,
                ia=np.searchsorted(ex[m][oex], t, "left"), ib=np.searchsorted(en[m][oen], t, "left"),
                dt=np.bincount(np.searchsorted(t, ex[m][dead]), minlength=t.size).astype(float),
                dead=m[dead], ev=np.searchsorted(t, ex[m][dead])))

    @staticmethod
    def rs(B, v):
        """Sum of ``v`` over the risk set at each death time of block ``B`` (``v`` indexed within the block)."""
        ca = np.r_[np.cumsum(v[B["oex"]][::-1])[::-1], 0.0]
        cb = np.r_[np.cumsum(v[B["oen"]][::-1])[::-1], 0.0]
        return ca[B["ia"]] - cb[B["ib"]]

    @property
    def deaths(self) -> float:
        return float(sum(B["dt"].sum() for B in self.blocks))


def trim_mask(x, pct, reference=None):
    """Symmetric trimming: keep ``x`` between the ``pct``-th and ``(100 - pct)``-th percentiles of ``reference``.

    Percentiles use linear interpolation (numpy and pandas default). Ties at the cut points are retained,
    so fewer than ``pct``% may be removed at each end when exposure takes repeated values.
    """
    x = np.asarray(x, dtype=float)
    ref = x if reference is None else np.asarray(reference, dtype=float)
    lo, hi = np.quantile(ref, pct / 100.0), np.quantile(ref, 1.0 - pct / 100.0)
    return (x >= lo) & (x <= hi)


def effective_number(totals: Iterable[float]) -> float:
    """Effective number of units: (sum of totals)^2 / sum of squared totals, over units with a positive total.

    It equals the number of units when all totals are equal and 1 when a single unit carries everything.
    """
    v = np.asarray(list(totals), dtype=float)
    v = v[v > 0]
    if v.size == 0:
        return 0.0
    return float(v.sum() ** 2 / (v ** 2).sum())


def min_persistent(passes: Dict[Hashable, bool]) -> Optional[Hashable]:
    """Smallest grid value at which the criterion holds there and at every larger grid value; ``None`` if none."""
    keys = sorted(passes)
    for p in keys:
        if all(passes[s] for s in keys if s >= p):
            return p
    return None


def grid_interval(minimum, grid):
    """Interval on an integer grid that contains the exact minimum: (previous grid value, ``minimum``).

    Returns ``(None, minimum)`` when ``minimum`` is the first grid value (criterion already met at the start).
    """
    if minimum is None:
        return None
    g = sorted(grid)
    i = g.index(minimum)
    return (g[i - 1] if i > 0 else None, minimum)
