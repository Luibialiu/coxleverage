"""Simulated death processes: regenerate death times and re-apply a criterion.

Each replicate keeps every participant's entry age, stratum, location and potential end of follow-up and regenerates death
times from the stratum-specific baseline cumulative hazard of the null model (Nelson-Aalen on the observed data),
optionally multiplied by a relative risk. The criteria of :mod:`coxleverage.trimming` and
:mod:`coxleverage.support` are then applied to each simulated data set.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from ._core import RiskSets, as_arrays, as_exposure
from .support import DEFAULT_GRID, minimum_supported_percentile
from .trimming import EXPONENTIAL_RATIO, EXPONENTIAL_SHARE, minimum_sufficient_level

__all__ = ["NullBaseline", "potential_censoring_age", "relative_risk", "CalendarExposure",
           "simulate_minimum_sufficient", "simulate_minimum_supported"]


def potential_censoring_age(exit, event, death_date, end_date):
    """Age at which follow-up would have ended had the participant survived to ``end_date``.

    For deaths: age at death plus the time from the death date to ``end_date`` (the administrative end of follow-up,
    for example ``"2018-12-31"``); for survivors: ``exit``.
    """
    ex = np.asarray(exit, float)
    d = np.asarray(event).astype(int)
    dd = pd.to_datetime(pd.Series(death_date), errors="coerce")
    extra = ((pd.Timestamp(end_date) - dd).dt.days / 365.25).to_numpy()
    if np.any(np.isnan(extra[d == 1])):
        raise ValueError("every death needs a valid death_date")
    if np.any(extra[d == 1] < 0):
        raise ValueError("a death date lies after end_date")
    return ex + np.where(d == 1, np.nan_to_num(extra), 0.0)


class NullBaseline:
    """Stratum-specific baseline cumulative hazard of the null model (no exposure) on the observed data.

    Parameters
    ----------
    entry, exit, event, strata : survival data (see :func:`coxleverage._core.as_arrays`).
    censor_age : array or ``"observed"``
        Age at which a participant who does not die in a simulated replicate leaves follow-up: the potential end of
        follow-up (see :func:`potential_censoring_age`). For participants who died this is later than the observed
        age at death. Pass ``"observed"`` to use the observed exit for everyone, which shortens the follow-up of
        those who died and lowers the number of simulated deaths.
    """

    def __init__(self, entry, exit, event, strata=None, *, censor_age):
        self.en, self.ex, self.d, self.st = as_arrays(entry, exit, event, strata)
        if isinstance(censor_age, str):
            if censor_age != "observed":
                raise ValueError('censor_age must be an array or "observed"')
            self.cens = self.ex.copy()
        else:
            self.cens = np.asarray(censor_age, float)
            if self.cens.shape != self.ex.shape or not np.all(np.isfinite(self.cens)) or np.any(self.cens < self.ex - 1e-9):
                raise ValueError("censor_age must have one value per participant and be at least the observed exit")
        if self.d.sum() == 0:
            raise ValueError("no deaths: the baseline hazard is zero")
        E0 = RiskSets(self.en, self.ex, self.d, self.st)
        self.CH = {}
        for B in E0.blocks:
            if B["t"].size == 0:                  # a stratum without deaths has zero baseline hazard
                continue
            S0 = E0.rs(B, np.ones(B["m"].size))
            self.CH[self.st[B["m"][0]]] = (B["t"], np.cumsum(B["dt"] / S0))

    def cumulative_hazard(self, stratum, age):
        """Baseline cumulative hazard of stratum code ``stratum`` (codes in order of first appearance) at ``age``."""
        t, H = self.CH[stratum]
        i = np.searchsorted(t, age, "right")
        return np.where(i > 0, H[np.maximum(i - 1, 0)], 0.0)

    def simulate(self, rel, rng):
        """One replicate: returns ``(exit_sim, event_sim)``; ``rel`` is each participant's relative risk and ``rng`` a
        ``numpy.random.Generator`` (or a seed)."""
        rng = np.random.default_rng(rng)
        rel = np.asarray(rel, float)
        exs = self.cens.copy()
        ds = np.zeros(self.en.size, int)
        for g in self.CH:
            mm = self.st == g
            t, H = self.CH[g]
            Ha, Hc = self.cumulative_hazard(g, self.en[mm]), self.cumulative_hazard(g, self.cens[mm])
            tgt = Ha + rng.exponential(size=int(mm.sum())) / rel[mm]
            die = tgt < Hc
            j = np.searchsorted(H, tgt[die], "left")
            idx = np.flatnonzero(mm)
            exs[idx[die]] = t[np.minimum(j, t.size - 1)]
            ds[idx[die]] = 1
        return exs, ds

    def expected_deaths(self, rel):
        """Expected total number of deaths for relative risks ``rel``; also returns each participant's hazard."""
        dH = np.zeros(self.en.size)
        for g in self.CH:
            mm = self.st == g
            dH[mm] = self.cumulative_hazard(g, self.cens[mm]) - self.cumulative_hazard(g, self.en[mm])
        return float(np.sum(1 - np.exp(-dH * np.asarray(rel, float)))), dH

    def calibrate(self, rel):
        """Rescale ``rel`` so that the expected total number of deaths equals that under no association."""
        target, dH = self.expected_deaths(np.ones(self.en.size))
        rel = np.asarray(rel, float)
        f = lambda lk: float(np.sum(1 - np.exp(-dH * rel / math.exp(lk)))) - target  # noqa: E731
        return rel / math.exp(brentq(f, -20.0, 20.0, xtol=1e-12))


def relative_risk(z, hr_per_iqr, iqr, clip=None, center=None):
    """``exp(log(hr_per_iqr) / iqr * (z' - center))`` with ``z' = clip(z, *clip)``; ``center`` default median of z'."""
    z = np.asarray(z, float)
    zc = np.clip(z, *clip) if clip is not None else z
    c = np.median(zc) if center is None else center
    return np.exp(math.log(hr_per_iqr) / iqr * (zc - c))


class CalendarExposure:
    """Location-by-month exposure field, interpolated linearly between observed anchor months.

    Parameters
    ----------
    site, anchor_month, x : arrays
        Location, anchor month (integer months, for example ``year * 12 + month - 1``) and exposure of each
        participant; participants with the same location and anchor month must share the exposure.
    first_month, last_month : int
        Range of the grid (inclusive).
    """

    def __init__(self, site, anchor_month, x, first_month, last_month):
        self.months = np.arange(first_month, last_month + 1)
        t = (pd.DataFrame({"site": np.asarray(site), "a": np.asarray(anchor_month), "x": np.asarray(x, float)})
             .groupby(["site", "a"])["x"].first().reset_index())
        self.sites = np.array(sorted(t["site"].unique()))
        self.grid = np.vstack([np.interp(self.months, g.sort_values("a")["a"].to_numpy(), g.sort_values("a")["x"].to_numpy())
                               for _, g in t.groupby("site")])
        self.pos = np.searchsorted(self.sites, np.asarray(site))

    def at_month(self, month=None):
        """Exposure of each participant's location at ``month`` (default the last grid month)."""
        if month is None:
            return self.grid[self.pos, -1].copy()
        if not self.months[0] <= month <= self.months[-1]:
            raise ValueError("month outside the grid")
        return self.grid[self.pos, int(month - self.months[0])].copy()

    def reanchor(self, entry_age, entry_month, exit_sim, event_sim):
        """Exposure of each participant re-anchored to the simulated month of death (last month for survivors).

        ``entry_month`` is the calendar month at entry on the same integer scale, possibly fractional, for example
        ``anchor_month - (exit_age - entry_age) * 12``; the simulated month is ``round(entry_month + 12 * (exit_sim -
        entry_age))``.
        """
        cal = np.clip(np.rint(np.asarray(entry_month) + (np.asarray(exit_sim) - np.asarray(entry_age)) * 12).astype(int),
                      self.months[0], self.months[-1])
        cal = np.where(np.asarray(event_sim) == 1, cal, self.months[-1])
        return self.grid[self.pos, cal - self.months[0]]


def simulate_minimum_sufficient(baseline: NullBaseline, rel, replicates, rng, exposure: Callable = None, x=None,
                                levels=range(0, 11), extreme_pct=3.0,
                                share_max=EXPONENTIAL_SHARE, ratio_min=EXPONENTIAL_RATIO):
    """Minimum sufficient trimming level under simulated death processes.

    ``exposure(exit_sim, event_sim)`` returns the exposure used in a replicate (for example
    :meth:`CalendarExposure.reanchor`); if omitted, the fixed exposure ``x`` is used.
    Returns ``(levels_array, mean_deaths)``; ``nan`` marks replicates with no sufficient level.
    """
    if exposure is None and x is None:
        raise ValueError("give either exposure (a function) or x (fixed exposure)")
    rng = np.random.default_rng(rng)
    ts, Ds = [], []
    for _ in range(replicates):
        exs, ds = baseline.simulate(rel, rng)
        xs = exposure(exs, ds) if exposure is not None else x
        ts.append(minimum_sufficient_level(xs, baseline.en, exs, ds, baseline.st, levels, extreme_pct,
                                           share_max, ratio_min))
        Ds.append(int(ds.sum()))
    return np.array([np.nan if v is None else v for v in ts], float), float(np.mean(Ds))


def simulate_minimum_supported(baseline: NullBaseline, x, mask, rel, replicates, rng, *, site, M=1.25, grid=DEFAULT_GRID, low_pct=10):
    """Minimum supported percentile under simulated death processes, with exposure held at its observed value.

    Returns ``(percentiles, mean_deaths_in_sample, mean_deaths_at_or_below_low_pct)``.
    """
    x = as_exposure(x)
    mask = np.asarray(mask, bool)
    low = mask & (x <= np.quantile(x[mask], low_pct / 100))
    rng = np.random.default_rng(rng)
    ps, Ds, DR = [], [], []
    for _ in range(replicates):
        exs, ds = baseline.simulate(rel, rng)
        ps.append(minimum_supported_percentile(x, baseline.en, exs, ds, baseline.st, site=site, mask=mask, M=M, grid=grid))
        Ds.append(int(ds[mask].sum()))
        DR.append(int(ds[low].sum()))
    return np.array([np.nan if v is None else v for v in ps], float), float(np.mean(Ds)), float(np.mean(DR))
