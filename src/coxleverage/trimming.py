"""Leverage of the extreme exposure groups and sufficiency of symmetric trimming (trimming leverage diagnostic).

Every quantity is a function of the Cox score and information evaluated at a hazard ratio of 1 (or at a given
coefficient for :func:`extreme_group_accounting`) on age-scale, left-truncated, stratified risk sets with the
exposure as the only covariate. The diagnostic uses exposure, the risk-set structure and event times; the
sufficiency criterion uses no information on the association between exposure and death.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from ._core import RiskSets, as_arrays, as_exposure, as_site, grid_interval, min_persistent, trim_mask

__all__ = [
    "EXPONENTIAL_SHARE", "EXPONENTIAL_RATIO", "leverage", "person_information", "location_concentration",
    "minimum_sufficient_level", "trimming_profile", "TrimmingProfile", "onestep_decomposition",
    "onestep_by_range", "extreme_group_accounting",
]

#: Share of the information carried by the extreme groups (3% at each end) for an exponentially distributed
#: exposure; the sufficiency criterion requires the observed share not to exceed it.
EXPONENTIAL_SHARE = 0.4280
#: Effective number of deaths as a proportion of all deaths for an exponentially distributed exposure (1/9,
#: rounded up); the sufficiency criterion requires the observed ratio not to fall below it.
EXPONENTIAL_RATIO = 0.1112


# ---------------------------------------------------------------------------------------------------------------
# Leverage at a hazard ratio of 1
# ---------------------------------------------------------------------------------------------------------------
def leverage(x, entry, exit, event, strata=None, mask=None, extreme_pct=3.0):
    """Leverage of the two extreme groups of ``x`` within the sample ``mask``, at a hazard ratio of 1.

    Returns a dict with
    ``n``, ``deaths``;
    ``share`` - share of the Fisher information carried by participants below the ``extreme_pct``-th or above the
    ``(100 - extreme_pct)``-th percentile of the sample;
    ``eff_deaths`` - information squared divided by the sum over deaths of the fourth central moment of exposure in
    the risk set (scale-free; at most the number of deaths, equal to it for a balanced binary exposure);
    ``eff_death_ratio`` - ``eff_deaths`` divided by the number of deaths;
    ``upper_observed``, ``upper_expected``, ``upper_oe`` - observed and null-model expected deaths in the upper
    extreme group and their ratio.
    """
    en, ex, d, st = as_arrays(entry, exit, event, strata)
    x = as_exposure(x)
    mask = np.ones(x.size, bool) if mask is None else np.asarray(mask, bool)
    xs = x[mask]
    if d[mask].sum() == 0:
        raise ValueError("no deaths in the sample: the information is zero")
    lo, hi = np.quantile(xs, extreme_pct / 100.0), np.quantile(xs, 1.0 - extreme_pct / 100.0)
    tail = (x < lo) | (x > hi)
    up = x > hi
    E = RiskSets(en, ex, d, st, mask)
    FN = FI = FK = F0 = EU = 0.0
    for B in E.blocks:
        xx = x[B["m"]]
        tm = tail[B["m"]].astype(float)
        S = [E.rs(B, xx ** k) for k in range(5)]
        T = [E.rs(B, tm * xx ** k) for k in range(3)]
        m1 = S[1] / S[0]
        V = S[2] / S[0] - m1 ** 2
        VT = (T[2] - 2 * m1 * T[1] + m1 ** 2 * T[0]) / S[0]
        m4 = (S[4] - 4 * m1 * S[3] + 6 * m1 ** 2 * S[2] - 4 * m1 ** 3 * S[1] + m1 ** 4 * S[0]) / S[0]
        dt = B["dt"]
        FN += (dt * VT).sum()
        FI += (dt * V).sum()
        FK += (dt * m4).sum()
        F0 += dt.sum()
        EU += (dt * E.rs(B, up[B["m"]].astype(float)) / S[0]).sum()
    OU = int(d[mask & up].sum())
    return dict(n=int(mask.sum()), deaths=int(d[mask].sum()), share=FN / FI, eff_deaths=FI ** 2 / FK,
                eff_death_ratio=FI ** 2 / (FK * F0), upper_observed=OU, upper_expected=EU,
                upper_oe=OU / EU if EU > 0 else float("nan"))


def person_information(x, entry, exit, event, strata=None, mask=None):
    """Contribution of each participant to the Fisher information at a hazard ratio of 1.

    ``I_i`` is the integral over the participant's time at risk of ``(x_i - mean exposure of the risk set)^2``
    with respect to the null-model (Nelson-Aalen) cumulative hazard; the contributions sum to the information.
    Participants outside ``mask`` get 0.
    """
    en, ex, d, st = as_arrays(entry, exit, event, strata)
    x = as_exposure(x)
    mask = np.ones(x.size, bool) if mask is None else np.asarray(mask, bool)
    E = RiskSets(en, ex, d, st, mask)
    Ii = np.zeros(x.size)
    for B in E.blocks:
        m = B["m"]
        xx = x[m]
        t = B["t"]
        S0 = E.rs(B, np.ones(xx.size))
        S1 = E.rs(B, xx)
        xb = S1 / S0
        dL = B["dt"] / S0
        H0 = np.r_[0, np.cumsum(dL)]
        H1 = np.r_[0, np.cumsum(dL * xb)]
        H2 = np.r_[0, np.cumsum(dL * xb * xb)]
        a = np.searchsorted(t, en[m], "right")
        b_ = np.searchsorted(t, ex[m], "right")
        C0, C1, C2 = H0[b_] - H0[a], H1[b_] - H1[a], H2[b_] - H2[a]
        Ii[m] = xx * xx * C0 - 2 * xx * C1 + C2
    return Ii


def location_concentration(x, entry, exit, event, strata=None, *, site, mask=None, top=4):
    """Concentration of the information among locations (for example counties of residence).

    Returns ``n_locations`` (locations with positive information), ``eff_locations`` (squared total divided by
    the sum of squared location totals: the number of equally informative locations with the same concentration),
    ``top_share`` (share of the ``top`` most informative locations) and ``top_locations``.
    """
    x = as_exposure(x)
    mask = np.ones(x.size, bool) if mask is None else np.asarray(mask, bool)
    Ii = person_information(x, entry, exit, event, strata, mask)
    Is = pd.Series(Ii[mask]).groupby(as_site(site, x.size)[mask]).sum()
    total = Is.sum()
    order = Is.sort_values(ascending=False)
    return dict(n_locations=int((Is > 0).sum()), eff_locations=float(total ** 2 / (Is ** 2).sum()),
                top_share=float(order.iloc[:top].sum() / total), top_locations=list(order.index[:top]))


# ---------------------------------------------------------------------------------------------------------------
# Sufficiency criterion over a grid of trimming levels
# ---------------------------------------------------------------------------------------------------------------
def _meets(r, share_max, ratio_min):
    return (r["share"] <= share_max) and (r["eff_death_ratio"] >= ratio_min)


def minimum_sufficient_level(x, entry, exit, event, strata=None, levels=range(0, 11), extreme_pct=3.0,
                             share_max=EXPONENTIAL_SHARE, ratio_min=EXPONENTIAL_RATIO):
    """Smallest trimming level (percent at each end) meeting the criterion at that level and every larger level.

    Trimming cut points are recomputed from ``x`` itself. Returns ``None`` if no level qualifies.
    """
    en, ex, d, st = as_arrays(entry, exit, event, strata)
    x = as_exposure(x)
    adm = {}
    for t in levels:
        r = leverage(x, en, ex, d, st, trim_mask(x, t), extreme_pct)
        adm[t] = _meets(r, share_max, ratio_min)
    return min_persistent(adm)


@dataclass
class TrimmingProfile:
    """Result of :func:`trimming_profile`."""

    table: pd.DataFrame
    minimum_sufficient: Optional[int]
    interval: Optional[tuple]
    share_max: float
    ratio_min: float
    extra: Dict = field(default_factory=dict)

    def __repr__(self):
        return (f"TrimmingProfile(minimum_sufficient={self.minimum_sufficient}, interval={self.interval}, "
                f"levels={list(self.table['level'])})")


def trimming_profile(x, entry, exit, event, strata=None, site=None, levels=range(0, 11), extreme_pct=3.0,
                     share_max=EXPONENTIAL_SHARE, ratio_min=EXPONENTIAL_RATIO, top=4, reference=None):
    """Leverage diagnostic and sufficiency criterion for symmetric trimming at each level in ``levels``.

    At level ``t`` the participants below the ``t``-th or above the ``(100 - t)``-th percentile of ``reference``
    (default ``x``, the full cohort) are removed and every quantity is recomputed in the retained sample.

    Returns a :class:`TrimmingProfile`. Its table has one row per level with ``share``, ``eff_deaths``,
    ``eff_death_ratio``, ``upper_oe``, ``meets`` (criterion at that level), ``criterion_met`` (at that level and
    every larger level) and, if ``site`` is given, ``n_locations``, ``eff_locations`` and ``top_share``.
    ``interval`` is the interval on the integer grid that contains the exact minimum sufficient level.
    """
    en, ex, d, st = as_arrays(entry, exit, event, strata)
    x = as_exposure(x)
    ref = x if reference is None else as_exposure(reference)
    rows = []
    for t in levels:
        mk = trim_mask(x, t, ref)
        r = leverage(x, en, ex, d, st, mk, extreme_pct)
        r["level"] = t
        r["meets"] = _meets(r, share_max, ratio_min)
        if site is not None:
            loc = location_concentration(x, en, ex, d, st, site=site, mask=mk, top=top)
            r.update(n_locations=loc["n_locations"], eff_locations=loc["eff_locations"], top_share=loc["top_share"])
        rows.append(r)
    tab = pd.DataFrame(rows)
    tmin = min_persistent(dict(zip(tab["level"], tab["meets"])))
    tab["criterion_met"] = [tmin is not None and t >= tmin for t in tab["level"]]
    cols = ["level", "n", "deaths", "share", "eff_deaths", "eff_death_ratio", "upper_observed", "upper_expected",
            "upper_oe", "meets", "criterion_met"] + (["n_locations", "eff_locations", "top_share"] if site is not None else [])
    return TrimmingProfile(table=tab[cols], minimum_sufficient=tmin, interval=grid_interval(tmin, list(levels)),
                           share_max=share_max, ratio_min=ratio_min)


# ---------------------------------------------------------------------------------------------------------------
# Exact decomposition of the one-step log hazard ratio by exposure range
# ---------------------------------------------------------------------------------------------------------------
def onestep_decomposition(x, entry, exit, event, strata=None, mask=None, knots=()):
    """Exact threshold-contrast decomposition of the score and information at a hazard ratio of 1.

    Exposure within ``mask`` is split at ``knots`` into components ``g_r(x) = clip(x, k_r, k_{r+1}) - k_r`` that
    sum to ``x - min``. Returns ``(U, J, I, U_total)`` with ``U.sum() == U_total`` (score) and ``J.sum() == I``
    (information); ``J_r`` depends on exposure, risk sets and event times only.
    The one-step log hazard ratio ``U_total / I`` equals the ``J``-weighted mean of the range-specific
    ``U_r / J_r``.
    """
    en, ex, d, st = as_arrays(entry, exit, event, strata)
    x = as_exposure(x)
    mask = np.ones(x.size, bool) if mask is None else np.asarray(mask, bool)
    xm = x[mask]
    ks = [float(xm.min())] + [float(k) for k in knots] + [float(xm.max())]
    kn = [float(k) for k in knots]
    if any(b <= a for a, b in zip(kn[:-1], kn[1:])):
        raise ValueError("knots must be strictly increasing")
    comps = [np.clip(x, a, b) - a for a, b in zip(ks[:-1], ks[1:])]
    E = RiskSets(en, ex, d, st, mask)
    U = np.zeros(len(comps))
    J = np.zeros(len(comps))
    I = Ut = 0.0
    for B in E.blocks:
        xx = x[B["m"]]
        S0 = E.rs(B, np.ones(xx.size))
        S1 = E.rs(B, xx)
        S2 = E.rs(B, xx * xx)
        xb = S1 / S0
        I += (B["dt"] * (S2 / S0 - xb ** 2)).sum()
        Ut += (x[B["dead"]] - xb[B["ev"]]).sum()
        for r, g in enumerate(comps):
            gg = g[B["m"]]
            gb = E.rs(B, gg) / S0
            U[r] += (g[B["dead"]] - gb[B["ev"]]).sum()
            J[r] += (B["dt"] * (E.rs(B, gg * xx) / S0 - gb * xb)).sum()
    return U, J, I, Ut


def onestep_by_range(x, entry, exit, event, strata=None, trim_pct=0.0, cut_pct=3.0, reference=None):
    """One-step hazard ratio per IQR and its exact split into three exposure ranges.

    The cut points are the ``cut_pct``-th and ``(100 - cut_pct)``-th percentiles of ``reference`` (default ``x``,
    the full cohort); the sample is ``x`` trimmed by ``trim_pct`` at each end of ``reference``. Hazard ratios are
    per IQR of that sample. Returns ``hr_onestep``, ``iqr``, ``weights`` (below, central, above; sum to 1),
    ``hr_implied`` (``nan`` where a range carries no weight) and ``identity_residual``.
    """
    en, ex, d, st = as_arrays(entry, exit, event, strata)
    x = as_exposure(x)
    ref = x if reference is None else as_exposure(reference)
    lo, hi = np.quantile(ref, cut_pct / 100.0), np.quantile(ref, 1.0 - cut_pct / 100.0)
    mk = trim_mask(x, trim_pct, ref)
    U, J, I, Ut = onestep_decomposition(x, en, ex, d, st, mk, [lo, hi])
    iqr = float(np.subtract(*np.quantile(x[mk], [0.75, 0.25])))
    w = J / I
    ok = J > 1e-14 * I
    b = np.where(ok, U / np.where(ok, J, 1.0), np.nan)
    return dict(hr_onestep=math.exp(Ut / I * iqr), iqr=iqr, weights=w, hr_implied=np.exp(b * iqr),
                contributions=U / I * iqr, identity_residual=float(U.sum() - Ut), weight_sum=float(w.sum()),
                cut_points=(float(lo), float(hi)))


# ---------------------------------------------------------------------------------------------------------------
# Partial likelihood weight, score composition and limiting value at a given coefficient
# ---------------------------------------------------------------------------------------------------------------
class _Engine:
    """Weighted risk-set sums for a standardized exposure ``z`` at coefficient ``beta``."""

    def __init__(self, z, en, ex, d, st):
        self.z, self.d = z, d
        self.E = RiskSets(en, ex, d, st, np.ones(z.size, bool))
        self.blocks = self.E.blocks
        self.rs = RiskSets.rs

    def w(self, B, beta, rel=None):
        zz = self.z[B["m"]]
        e = np.exp(beta * zz - np.max(beta * zz))
        return e if rel is None else e * rel[B["m"]]

    def info_share(self, beta, tail):
        num = den = 0.0
        for B in self.blocks:
            zz = self.z[B["m"]]
            w = self.w(B, beta)
            S0, S1, S2 = self.rs(B, w), self.rs(B, w * zz), self.rs(B, w * zz * zz)
            tm = tail[B["m"]].astype(float)
            T0, T1, T2 = self.rs(B, w * tm), self.rs(B, w * tm * zz), self.rs(B, w * tm * zz * zz)
            xb = S1 / S0
            num += (B["dt"] * (T2 - 2 * xb * T1 + xb * xb * T0) / S0).sum()
            den += (B["dt"] * (S2 / S0 - xb * xb)).sum()
        return num / den

    def weight_share(self, beta, mask):
        W = P = D = 0.0
        for B in self.blocks:
            w, w0 = self.w(B, beta), np.ones(B["m"].size)
            mm = mask[B["m"]].astype(float)
            W += (B["dt"] * self.rs(B, w * mm) / self.rs(B, w)).sum()
            P += (B["dt"] * self.rs(B, w0 * mm) / self.rs(B, w0)).sum()
            D += B["dt"].sum()
        return W / D, P / D

    def score_channels(self, beta, tail):
        own = cont = tev = U = 0.0
        for B in self.blocks:
            zz = self.z[B["m"]]
            w = self.w(B, beta)
            tm = tail[B["m"]].astype(float)
            S0, S1 = self.rs(B, w), self.rs(B, w * zz)
            T0, T1 = self.rs(B, w * tm), self.rs(B, w * tm * zz)
            zb = S1 / S0
            zbB = np.where(S0 - T0 > 0, (S1 - T1) / np.maximum(S0 - T0, 1e-300), zb)
            zbT = np.where(T0 > 0, T1 / np.maximum(T0, 1e-300), 0.0)
            WT = T0 / S0
            ids, ei = B["dead"], B["ev"]
            isT = tail[ids]
            zi = self.z[ids]
            U += (zi - zb[ei]).sum()
            tev += (zi - zb[ei])[isT].sum()
            own += (zi - zbB[ei])[~isT].sum()
            cont += (-(WT[ei] * (zbT[ei] - zbB[ei])))[~isT].sum()
        return own, cont, tev, U

    def u_pop(self, beta, beta_B, rel, mask):
        tot = 0.0
        for B in self.blocks:
            zz = self.z[B["m"]]
            mk = mask[B["m"]]
            wt = self.w(B, beta_B, rel * mask)
            wm = self.w(B, beta) * mk
            St0, St1, Sm0, Sm1 = self.rs(B, wt), self.rs(B, wt * zz), self.rs(B, wm), self.rs(B, wm * zz)
            dk = np.bincount(B["ev"], weights=mask[B["dead"]].astype(float), minlength=B["t"].size)
            ok = (St0 > 0) & (Sm0 > 0) & (dk > 0)
            tot += (dk[ok] * (St1[ok] / St0[ok] - Sm1[ok] / Sm0[ok])).sum()
        return tot

    def expected_in(self, beta_B, rel, sub):
        e = 0.0
        for B in self.blocks:
            wt = self.w(B, beta_B, rel)
            e += (B["dt"] * self.rs(B, wt * sub[B["m"]]) / self.rs(B, wt)).sum()
        return e

    def root(self, beta_B, rel, mask, lo=-5.0, hi=5.0):
        return brentq(lambda b: self.u_pop(b, beta_B, rel, mask), lo, hi, xtol=1e-13)


def extreme_group_accounting(x, entry, exit, event, strata=None, hr_per_iqr=None, extreme_pct=3.0,
                             calibration_iterations=80):
    """Partial likelihood weight, score composition and limiting value at a given (reported) coefficient.

    The extreme groups are the participants below the ``extreme_pct``-th or above the ``(100 - extreme_pct)``-th
    percentile of the full cohort; the central group lies between these cut points. ``hr_per_iqr`` is a reported
    hazard ratio per IQR of the trimmed sample (for example the primary Cox estimate after trimming); it is applied
    to the exposure-only risk sets of the full cohort. No model is fitted.

    Returns a dict with
    ``upper_n``, ``upper_deaths``, ``lower_n``, ``lower_deaths``;
    ``upper_risk_set_share`` and ``upper_weight_share`` - the group's average share of the risk sets by number
    and by partial likelihood weight (relative risk), averaged over deaths (likewise ``lower_*``);
    ``upper_expected`` - deaths expected in the upper group under the log-linear extension of the coefficient;
    ``score_own``, ``score_shift``, ``score_extreme``, ``score`` - exact split of the score: deaths in the central
    group compared with the central mean, the shift of the risk-set mean caused by the extreme groups, and deaths
    in the extreme groups;
    ``hr_limit_both``, ``hr_limit_upper``, ``hr_limit_lower`` - limiting value (root of the score equation of a
    single log-linear coefficient; Struthers and Kalbfleisch 1986) as a hazard ratio per IQR of the full cohort,
    when the named extreme groups are calibrated to their observed deaths and everyone else follows the
    coefficient;
    ``share_at_null`` and checks ``check_no_misfit``, ``check_no_tails`` (both should be about 0).
    """
    if hr_per_iqr is None:
        raise ValueError("hr_per_iqr (the reported hazard ratio per IQR of the trimmed sample) is required")
    en, ex, d, st = as_arrays(entry, exit, event, strata)
    x = as_exposure(x)
    if d.sum() == 0:
        raise ValueError("no deaths: the accounting is undefined")
    lo3, hi3 = np.quantile(x, extreme_pct / 100.0), np.quantile(x, 1.0 - extreme_pct / 100.0)
    keep3 = (x >= lo3) & (x <= hi3)
    tail = ~keep3
    upper = x > hi3
    lower = x < lo3
    sd = x.std()
    z = (x - x.mean()) / sd
    E = _Engine(z, en, ex, d, st)
    iqr3 = float(np.subtract(*np.quantile(x[keep3], [0.75, 0.25])))
    iqr0 = float(np.subtract(*np.quantile(x, [0.75, 0.25])))
    bB = math.log(hr_per_iqr) / iqr3 * sd

    def hr(b, iqr):
        return math.exp(b / sd * iqr)

    ones = np.ones(x.size)
    r = dict(upper_n=int(upper.sum()), upper_deaths=int(d[upper].sum()), lower_n=int(lower.sum()),
             lower_deaths=int(d[lower].sum()))
    r["share_at_null"] = E.info_share(0.0, tail)
    r["upper_weight_share"], r["upper_risk_set_share"] = E.weight_share(bB, upper)
    r["lower_weight_share"], r["lower_risk_set_share"] = E.weight_share(bB, lower)
    D = int(d.sum())
    r["upper_expected"] = r["upper_weight_share"] * D
    r["lower_expected"] = r["lower_weight_share"] * D
    own, cont, tev, U = E.score_channels(bB, tail)
    r.update(score_own=own, score_shift=cont, score_extreme=tev, score=U)
    cU = cL = 1.0
    for _ in range(calibration_iterations):
        rel = np.where(upper, 1 / cU, np.where(lower, 1 / cL, 1.0))
        eu = E.expected_in(bB, rel, upper.astype(float))
        el = E.expected_in(bB, rel, lower.astype(float))
        cU *= eu / max(r["upper_deaths"], 0.5)
        cL *= el / max(r["lower_deaths"], 0.5)
    rel = np.where(upper, 1 / cU, np.where(lower, 1 / cL, 1.0))
    r["calibration_upper"], r["calibration_lower"] = cU, cL

    def limit(rel_):
        try:
            return hr(E.root(bB, rel_, ones), iqr0)
        except ValueError:                        # no root within the search range of the standardized coefficient
            return float("nan")

    r["hr_limit_both"] = limit(rel)
    r["hr_limit_upper"] = limit(np.where(upper, 1 / cU, 1.0))
    r["hr_limit_lower"] = limit(np.where(lower, 1 / cL, 1.0))
    r["check_no_misfit"] = abs(E.root(bB, ones, ones) - bB)
    r["check_no_tails"] = abs(E.root(bB, ones, keep3.astype(float)) - bB)
    try:
        r["calibration_upper_at_hr1"] = brentq(lambda c: E.root(bB, np.where(upper, 1 / c, 1.0), ones), 1.0, 1e7,
                                               xtol=1e-8)
    except ValueError:
        r["calibration_upper_at_hr1"] = float("nan")
    r["iqr_trimmed"], r["iqr_full"] = iqr3, iqr0
    return {k: (float(v) if isinstance(v, np.floating) else v) for k, v in r.items()}
