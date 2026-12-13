"""Mathematical properties that hold for any data, checked on independent constructions."""
import math

import numpy as np
import pytest
from scipy import stats

import coxleverage as cl
from coxleverage._core import RiskSets, as_arrays


def single_risk_set(x, deaths):
    """Everyone enters at 0 and leaves at 1; ``deaths`` participants die at 1 (one tied death time)."""
    n = x.size
    d = np.zeros(n, int)
    d[np.linspace(0, n - 1, deaths).astype(int)] = 1
    return np.zeros(n), np.ones(n), d, np.zeros(n, int)


def test_exponential_benchmarks():
    """For an exponentially distributed exposure the extreme 3% groups carry 42.8% of the information and the
    effective number of deaths is 1/9 of the deaths: the reference values of the sufficiency criterion."""
    n = 400_000
    x = -np.log(1 - (np.arange(n) + 0.5) / n)
    r = cl.leverage(x, *single_risk_set(x, 2000))
    assert abs(r["share"] - cl.EXPONENTIAL_SHARE) < 2e-3
    assert abs(r["eff_death_ratio"] - 1 / 9) < 2e-3
    assert abs(cl.EXPONENTIAL_SHARE - 0.42798) < 1e-4 and cl.EXPONENTIAL_RATIO >= 1 / 9


def test_normal_benchmarks():
    n = 400_000
    x = stats.norm.ppf((np.arange(n) + 0.5) / n)
    r = cl.leverage(x, *single_risk_set(x, 2000))
    assert abs(r["share"] - 0.316) < 2e-3
    assert abs(r["eff_death_ratio"] - 1 / 3) < 2e-3


def test_effective_deaths_balanced_binary():
    x = np.r_[np.zeros(5000), np.ones(5000)]
    r = cl.leverage(x, *single_risk_set(x, 400), extreme_pct=0.0)
    assert abs(r["eff_deaths"] - 400) < 1e-6


def test_person_information_sums_to_information(cohort, surv):
    x = cohort["x1"].to_numpy()
    Ii = cl.person_information(x, *surv)
    U, J, I, Ut = cl.onestep_decomposition(x, *surv)
    assert abs(Ii.sum() - I) / I < 1e-10
    assert abs(J.sum() - I) / I < 1e-10


def test_reference_information_identity_and_brute_force(cohort, surv):
    x = cohort["x2"].to_numpy()
    mask = cl.trim_mask(x, 3)
    en, ex, d, st = as_arrays(*surv)
    E = RiskSets(en, ex, d, st, mask)
    for p in (5, 10):
        c = float(np.quantile(x[mask], p / 100))
        r = cl.reference_information(E, mask & (x <= c), cohort["site"].to_numpy(), want_all=True)
        assert abs(r["Ii"].sum() + r["Ij"].sum() - r["I"]) / r["I"] < 1e-10
        assert abs(cl.brute_information(x, *surv, mask=mask, c=c) - r["I"]) / r["I"] < 1e-10


def test_information_nondecreasing_over_grid(cohort, surv):
    s = cl.lesb(cohort["x1"].to_numpy(), *surv, site=cohort["site"].to_numpy())
    info = s.table["information"].to_numpy()
    assert (s.table["qmax"] <= 0.5).all()
    assert np.all(np.diff(info) >= -1e-9)


def test_invariance(cohort, surv):
    """The minimum supported percentile depends on ranks only and not on location labels."""
    x = cohort["x3"].to_numpy()
    site = cohort["site"].to_numpy()
    mask = cl.trim_mask(x, 3)
    p0 = cl.minimum_supported_percentile(x, *surv, site=site, mask=mask)
    rng = np.random.default_rng(1)
    perm = dict(zip(np.unique(site), rng.permutation(np.unique(site))))
    assert cl.minimum_supported_percentile(np.log(x), *surv, site=site, mask=mask) == p0
    assert cl.minimum_supported_percentile(x * 1000.0, *surv, site=site, mask=mask) == p0
    assert cl.minimum_supported_percentile(x, *surv, site=np.array([perm[s] for s in site]), mask=mask) == p0


def _synthetic_case(blocks_per_county, D, N_pct=100, seed=0):
    rng = np.random.default_rng(seed)
    n = 100 * N_pct
    x = np.arange(1, n + 1, dtype=float)
    site = np.concatenate([np.full(nb * N_pct, j) for j, nb in enumerate(blocks_per_county)])
    d = np.zeros(n, int)
    d[rng.choice(n, size=D, replace=False)] = 1
    return x, np.zeros(n), np.ones(n), d, np.zeros(n, int), site


def _oracle(blocks_per_county, D, M, grid=range(5, 21)):
    """Closed form for one risk set: I = D q (1 - q) with q = p / 100; effective counties from block counts."""
    bounds = np.cumsum([0] + list(blocks_per_county))
    ok = {}
    for p in grid:
        ng = np.array([max(0, min(p, hi) - lo) for lo, hi in zip(bounds[:-1], bounds[1:])], float)
        ng = ng[ng > 0]
        G = ng.sum() ** 2 / (ng ** 2).sum()
        q = p / 100
        req = float("inf") if G < 2 else (stats.t.ppf(0.975, G - 1) / math.log(M)) ** 2
        ok[p] = D * q * (1 - q) >= req
    return cl.min_persistent(ok)


CASES = [([1] * 100, 1000, 1.25), ([1] * 100, 1500, 1.25), ([1] * 100, 3000, 1.25), ([1] * 100, 800, 1.30),
         ([1] * 100, 2000, 1.20), ([6] + [1] * 94, 1500, 1.25), ([1] * 5 + [10] + [1] * 85, 1500, 1.25),
         ([1] * 8 + [12] + [1] * 80, 2500, 1.25), ([1] * 13 + [7] + [1] * 80, 1200, 1.40), ([3] * 33 + [1], 2000, 1.25),
         ([100], 2000, 1.25), ([1] * 100, 0, 1.25), ([1] * 100, 400, 1.25), ([2] * 50, 1500, 1.30)]


@pytest.mark.parametrize("j", range(len(CASES)))
def test_hidden_label_oracle(j):
    bpc, D, M = CASES[j]
    x, en, ex, d, st, site = _synthetic_case(bpc, D, seed=j)
    if D == 0:
        assert cl.minimum_supported_percentile(x, en, ex, d, st, site=site, M=M) is None
        return
    assert cl.minimum_supported_percentile(x, en, ex, d, st, site=site, M=M) == _oracle(bpc, D, M)


def test_ordering_of_counterfactual_fractions(cohort):
    x = cohort["x1"].to_numpy()
    xs = x[cl.trim_mask(x, 3)]
    cs = np.quantile(xs, [0.0, 0.05, 0.10, 0.35])
    L = cl.counterfactual_ladder(xs, 1.2, dict(zip("abcd", cs)), uniform=(cs[0], cs[1]))
    af = L["impact_fraction"].to_numpy()
    assert np.all(np.diff(af[:4]) <= 1e-15)
    assert af[0] >= af[4] >= af[1]


def test_calibration_keeps_expected_deaths(cohort, surv):
    base = cl.NullBaseline(*surv, censor_age=cohort["censor_age"].to_numpy())
    rel = base.calibrate(np.exp(0.5 * cohort["x1"].to_numpy()))
    e1, _ = base.expected_deaths(rel)
    e0, _ = base.expected_deaths(np.ones(rel.size))
    assert abs(e1 - e0) < 1e-6


def test_simulation_reproducible(cohort, surv):
    base = cl.NullBaseline(*surv, censor_age=cohort["censor_age"].to_numpy())
    a = base.simulate(np.ones(surv[0].size), np.random.default_rng(5))
    b = base.simulate(np.ones(surv[0].size), np.random.default_rng(5))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert np.all(a[0] > surv[0])
    # simulated deaths with the potential end of follow-up are close to the observed number
    sims = [base.simulate(np.ones(surv[0].size), np.random.default_rng(s))[1].sum() for s in range(5)]
    assert abs(np.mean(sims) - surv[2].sum()) < 0.05 * surv[2].sum()


def test_strata_labels_equal_codes(cohort, surv):
    """Raw labels and integer codes in order of first appearance give the same random streams."""
    labels = np.where(surv[3] == surv[3][0], "z_first", "a_second")   # first label sorts last
    cens = cohort["censor_age"].to_numpy()
    a = cl.NullBaseline(*surv[:3], labels, censor_age=cens).simulate(np.ones(labels.size), np.random.default_rng(3))
    b = cl.NullBaseline(*surv, censor_age=cens).simulate(np.ones(labels.size), np.random.default_rng(3))
    assert np.array_equal(a[0], b[0])


def test_stratum_without_deaths():
    rng = np.random.default_rng(0)
    n = 400
    en = rng.uniform(20, 60, n)
    ex = en + rng.uniform(1, 5, n)
    d = (rng.uniform(size=n) < 0.2).astype(int)
    st = np.r_[np.zeros(n // 2, int), np.ones(n // 2, int)]
    d[st == 1] = 0
    base = cl.NullBaseline(en, ex, d, st, censor_age="observed")
    exs, ds = base.simulate(np.ones(n), rng)
    assert ds[st == 1].sum() == 0


def test_input_validation():
    with pytest.raises(ValueError):
        cl.leverage([1.0, 2.0], [1.0, 1.0], [0.5, 2.0], [0, 1])
    with pytest.raises(ValueError):
        cl.leverage([1.0, 2.0], [0.0, 0.0], [1.0, 2.0], [0, 2])
    with pytest.raises(ValueError):
        cl.required_information(5.0, 1.25, critical="z")
    with pytest.raises(ValueError):                                   # missing exposure
        cl.leverage([1.0, np.nan], [0.0, 0.0], [1.0, 2.0], [0, 1])
    with pytest.raises(ValueError):                                   # no deaths
        cl.extreme_group_accounting(np.arange(50.0), np.zeros(50), np.ones(50), np.zeros(50, int), hr_per_iqr=1.1)
    with pytest.raises(ValueError):                                   # knots not increasing
        cl.onestep_decomposition(np.arange(50.0), np.zeros(50), np.ones(50), np.r_[np.ones(5, int), np.zeros(45, int)],
                                 knots=[30.0, 10.0])
    with pytest.raises(TypeError):                                    # the potential end of follow-up is required
        cl.NullBaseline([0.0, 0.0], [1.0, 2.0], [1, 0])
    with pytest.raises(ValueError):                                   # missing location
        cl.location_concentration([1.0, 2.0, 3.0], [0.0] * 3, [1.0, 2.0, 3.0], [1, 0, 1], site=[1, None, 2])


def test_potential_censoring_age():
    ex = np.array([60.0, 70.5])
    out = cl.potential_censoring_age(ex, [1, 0], ["2017-12-31", None], end_date="2018-12-31")
    assert abs(out[0] - (60.0 + 365 / 365.25)) < 1e-12 and out[1] == 70.5
    with pytest.raises(ValueError):
        cl.potential_censoring_age(ex, [1, 0], ["2019-06-30", None], end_date="2018-12-31")
    assert cl.required_information(1.5, 1.25) == float("inf")


def test_grid_helpers():
    assert cl.min_persistent({0: False, 1: True, 2: False, 3: True, 4: True}) == 3
    assert cl.min_persistent({0: False, 1: False}) is None
    assert cl.grid_interval(3, range(0, 11)) == (2, 3)
    assert cl.grid_interval(5, range(5, 21)) == (None, 5)
    assert abs(cl.effective_number([1, 1, 1, 1]) - 4) < 1e-12
    assert cl.prob_all_retained_are_deaths(100, 10, 4, 4) == math.comb(10, 4) / math.comb(100, 4)
    assert math.isnan(cl.prob_all_retained_are_deaths(100, 10, 4, 3))
    assert cl.percentile_bracket(34.6) == "34 to 35" and cl.percentile_bracket(float("nan")) == ""
