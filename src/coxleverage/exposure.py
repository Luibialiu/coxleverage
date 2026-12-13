"""Checks on the exposure field that explain where extreme exposures come from (exposure data only)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

__all__ = ["within_cell_range", "step_onset", "prob_all_retained_are_deaths"]


def within_cell_range(x, site, anchor_month):
    """Number of location-by-anchor-month cells and the largest exposure range within a cell.

    A largest range of 0 means that participants sharing a location and anchor month carry identical exposure,
    so extreme values are properties of the exposure field rather than of individual measurements.
    """
    g = (pd.DataFrame({"site": np.asarray(site), "a": np.asarray(anchor_month), "x": np.asarray(x, float)})
         .groupby(["site", "a"])["x"].agg(lambda s: s.max() - s.min()))
    return dict(cells=int(len(g)), max_range=float(g.max()))


def step_onset(x, site, anchor_month, event, group, candidates, final_month, window):
    """Locate the onset month of a step in a moving-window exposure from the exposure data alone.

    For each candidate onset month and each location in ``group`` whose exposure at ``final_month`` is at least
    twice its pre-onset level (median exposure of deaths anchored before the onset), the monthly excess implied by
    each post-onset anchor month is ``(x - pre) * window / min(months since onset + 1, window)``; a correctly placed
    onset makes these implied excesses equal. ``window`` is the length of the exposure window in months (for example
    61 for the anchor month and the preceding 60 months). Returns ``(onset, mean coefficient of variation)`` for the candidate
    minimizing the mean coefficient of variation across locations, or ``(None, inf)``.
    """
    x = np.asarray(x, float)
    site = np.asarray(site)
    anchor = np.asarray(anchor_month)
    d = np.asarray(event).astype(int)
    grp = np.asarray(group, bool)
    best = (None, np.inf)
    for onset in candidates:
        cvs = []
        for cid in np.unique(site[grp]):
            m = grp & (site == cid)
            pre = x[m & (d == 1) & (anchor < onset)]
            if pre.size == 0:
                continue
            e_pre = np.median(pre)
            u = pd.Series(x[m]).groupby(anchor[m]).first()
            u = u[u.index >= onset]
            if len(u) < 2 or final_month not in u.index or u.loc[final_month] < 2 * e_pre:
                continue
            npost = np.minimum(u.index.values - onset + 1, window)
            impl = (u.values - e_pre) * window / npost
            if np.mean(impl) != 0:
                cvs.append(abs(np.std(impl, ddof=1) / np.mean(impl)))
        if cvs and np.mean(cvs) < best[1]:
            best = (onset, float(np.mean(cvs)))
    return best


def prob_all_retained_are_deaths(n, deaths, retained, retained_deaths):
    """Probability that every retained participant is a death if ``retained`` of ``n`` participants (``deaths`` of
    them deaths) were kept at random (hypergeometric).

    Reported only when it describes what was observed, that is when all retained participants died
    (``retained_deaths == retained``) and at least one participant was retained; otherwise returns ``nan``.
    """
    if retained_deaths != retained or retained > deaths or retained == 0:
        return float("nan")
    return math.comb(deaths, retained) / math.comb(n, retained)
