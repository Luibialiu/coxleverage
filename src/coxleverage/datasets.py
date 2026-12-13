"""Synthetic cohort for examples and tests (no real participant data are shipped with this package)."""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["synthetic_cohort"]


def synthetic_cohort(n=6000, n_sites=120, step_sites=3, hr_per_unit=1.0, seed=2026):
    """Simulated cohort with county exposure from a 61-month moving window and a few counties with a calendar step.

    Each participant enters between 2010 and 2012 at age 16 to 80 and is followed to December 2018; deaths follow a
    Gompertz hazard multiplied by ``hr_per_unit ** x``. Exposure is the county mean over the anchor month (month of
    death, or December 2018 for survivors) and the preceding 60 months, so participants sharing a county and anchor
    month share the exposure. In ``step_sites`` counties the monthly concentration rises fourfold from January
    2016, which creates an upper tail concentrated in few counties.

    Returns a DataFrame with ``id, site, sex, entry_age, exit_age, censor_age, death, entry_month, anchor_month,
    death_date, x``; ``censor_age`` is the age at the end of follow-up had the participant survived.
    Months are integers ``year * 12 + month - 1``.
    """
    rng = np.random.default_rng(seed)
    m0, m1 = 2006 * 12, 2018 * 12 + 11
    months = np.arange(m0, m1 + 1)
    base = rng.lognormal(mean=0.4, sigma=0.25, size=n_sites)
    series = base[:, None] * (1 + 0.05 * np.sin(2 * np.pi * (months % 12) / 12))[None, :]
    series = series * rng.lognormal(0, 0.03, size=series.shape)
    steps = rng.choice(n_sites, size=step_sites, replace=False)
    series[np.ix_(steps, np.flatnonzero(months >= 2016 * 12))] *= 4.0
    csum = np.cumsum(np.c_[np.zeros(n_sites), series], axis=1)

    def window_mean(s, a):
        j = a - m0
        lo = np.maximum(j - 60, 0)
        return (csum[s, j + 1] - csum[s, lo]) / (j + 1 - lo)

    site = rng.integers(0, n_sites, size=n)
    sex = rng.integers(0, 2, size=n)
    entry_month = rng.integers(2010 * 12, 2013 * 12, size=n)
    entry_age = rng.uniform(16, 80, size=n)
    follow = (m1 + 1 - entry_month) / 12.0
    x_entry = window_mean(site, entry_month)
    a, b = 1e-4 * np.where(sex == 1, 1.4, 1.0), 0.09
    h0 = a * np.exp(b * entry_age) * hr_per_unit ** x_entry
    u = rng.uniform(size=n)
    t_death = np.log1p(-np.log(u) * b / h0) / b
    death = (t_death < follow).astype(int)
    time = np.where(death == 1, t_death, follow)
    anchor = np.where(death == 1, np.minimum(entry_month + np.floor(time * 12).astype(int), m1), m1)
    x = window_mean(site, anchor)
    base_date = pd.to_datetime([f"{m // 12}-{m % 12 + 1:02d}-15" for m in anchor])
    death_date = pd.Series(np.where(death == 1, base_date.astype(str), None))
    return pd.DataFrame(dict(id=np.arange(n), site=site, sex=sex, entry_age=entry_age, exit_age=entry_age + time,
                             censor_age=entry_age + follow,
                             death=death, entry_month=entry_month, anchor_month=anchor, death_date=death_date, x=x))
