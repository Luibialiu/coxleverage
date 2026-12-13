"""Counterfactual exposures compared on one exposure distribution and one log-linear risk function.

These fractions compare counterfactuals with each other; they are not burden estimates.
"""
from __future__ import annotations

import math
from typing import Mapping

import numpy as np
import pandas as pd

from ._core import as_exposure

__all__ = ["ecdf_rank", "pif_cap", "pif_uniform", "counterfactual_ladder", "percentile_bracket"]


def ecdf_rank(x, c):
    """Percentile position of ``c``: percentage of ``x`` at or below ``c`` (right-continuous empirical CDF)."""
    return 100.0 * float(np.mean(np.asarray(x, float) <= c))


def percentile_bracket(rank):
    """Integer bracket of a percentile position, for example 34.6 -> '34 to 35' (an integer stays as is)."""
    if rank is None or not np.isfinite(rank):
        return ""
    lo, hi = int(math.floor(rank)), int(math.ceil(rank))
    return f"{lo}" if lo == hi else f"{lo} to {hi}"


def pif_cap(x, beta, c):
    """Population impact fraction of lowering every exposure above ``c`` to ``c`` (others unchanged).

    Relative risk ``exp(beta * x)``; ``beta`` is the log hazard ratio per unit of ``x``.
    When risk does not decrease with exposure above ``c``, the fraction cannot increase as ``c`` increases.
    """
    x = np.asarray(x, float)
    return 1.0 - float(np.mean(np.exp(beta * np.minimum(x, c)))) / float(np.mean(np.exp(beta * x)))


def pif_uniform(x, beta, low, high, points=401):
    """Mean of :func:`pif_cap` over ``points`` counterfactuals spread evenly from ``low`` to ``high``."""
    return float(np.mean([pif_cap(x, beta, cc) for cc in np.linspace(low, high, points)]))


def counterfactual_ladder(x, hr_per_iqr, counterfactuals: Mapping[str, float], uniform=None, iqr=None):
    """Percentile position and population impact fraction of named counterfactual concentrations.

    Returns a DataFrame with ``counterfactual``, ``concentration``, ``percentile_position`` and ``impact_fraction``
    (fraction of the risk in the sample removed by lowering exposure above the counterfactual to it).

    Parameters
    ----------
    x : array
        Exposure of the analysis sample.
    hr_per_iqr : float
        Hazard ratio per IQR of ``x`` (log-linear), for example the primary estimate.
    counterfactuals : mapping name -> concentration
    uniform : tuple (low, high), optional
        Adds a row for the uniform distribution between ``low`` and ``high`` (mean over 401 counterfactuals).
    iqr : float, optional
        IQR used to convert ``hr_per_iqr``; default the IQR of ``x``.
    """
    x = as_exposure(x)
    iqr = float(np.subtract(*np.quantile(x, [0.75, 0.25]))) if iqr is None else float(iqr)
    beta = math.log(hr_per_iqr) / iqr
    rows = [dict(counterfactual=k, concentration=float(v), percentile_position=ecdf_rank(x, v),
                 impact_fraction=pif_cap(x, beta, v)) for k, v in counterfactuals.items()]
    if uniform is not None:
        rows.append(dict(counterfactual=f"uniform({uniform[0]:.4g}, {uniform[1]:.4g})", concentration=float("nan"),
                         percentile_position=float("nan"),
                         impact_fraction=pif_uniform(x, beta, uniform[0], uniform[1])))
    return pd.DataFrame(rows)
