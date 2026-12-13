"""The package reproduces values produced by the original analysis code on the same synthetic cohort."""
import numpy as np
import pytest

import coxleverage as cl
from conftest import EXPOSURES

RTOL = 1e-10


def _arr(v):
    return np.array([np.nan if u is None else float(u) for u in np.atleast_1d(np.asarray(v, dtype=object))], float)


def close(a, b, rtol=RTOL):
    a, b = _arr(a), _arr(b)
    np.testing.assert_allclose(a, b, rtol=rtol, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize("k", EXPOSURES)
def test_trimming_profile(cohort, surv, ref, k):
    prof = cl.trimming_profile(cohort[k].to_numpy(), *surv, site=cohort["site"].to_numpy(), levels=range(0, 11))
    exp = ref["values"][f"trimming/{k}/profile"]
    for col, v in exp.items():
        close(prof.table[col].to_numpy(), v)
    assert prof.minimum_sufficient == ref["values"][f"trimming/{k}/minimum_sufficient"]


@pytest.mark.parametrize("k", EXPOSURES)
@pytest.mark.parametrize("t", [0, 1, 2, 3])
def test_onestep(cohort, surv, ref, k, t):
    o = cl.onestep_by_range(cohort[k].to_numpy(), *surv, trim_pct=t, cut_pct=3)
    exp = ref["values"][f"trimming/{k}/onestep/{t}"]
    close(o["hr_onestep"], exp["hr_onestep"])
    close(o["weights"], exp["weights"])
    close(o["hr_implied"], exp["hr_implied"])
    assert abs(o["identity_residual"]) < 1e-8
    assert abs(o["weight_sum"] - 1) < 1e-10


@pytest.mark.parametrize("k", EXPOSURES)
def test_accounting(cohort, surv, ref, k):
    exp = ref["values"][f"trimming/{k}/accounting"]
    acc = cl.extreme_group_accounting(cohort[k].to_numpy(), *surv, hr_per_iqr=exp["hr_per_iqr"])
    for key, v in exp.items():
        if key == "hr_per_iqr":
            continue
        tol = 1e-6 if key == "calibration_upper_at_hr1" else RTOL
        np.testing.assert_allclose(acc[key], v, rtol=tol)
    assert acc["check_no_misfit"] < 1e-9 and acc["check_no_tails"] < 1e-9
    assert abs(acc["score_own"] + acc["score_shift"] + acc["score_extreme"] - acc["score"]) < 1e-8


@pytest.mark.parametrize("k", EXPOSURES)
def test_within_cell(cohort, ref, k):
    wr = cl.within_cell_range(cohort[k], cohort["site"], cohort["anchor_month"])
    close([wr["cells"], wr["max_range"]], ref["values"][f"trimming/{k}/within_cell"])


@pytest.mark.parametrize("k", EXPOSURES)
def test_step_onset(cohort, ref, k):
    on = cl.step_onset(cohort[k].to_numpy(), cohort["site"].to_numpy(), cohort["anchor_month"].to_numpy(),
                       cohort["death"].to_numpy(), cohort["group"].to_numpy() == 1, range(2015 * 12, 2017 * 12 + 1),
                       2018 * 12 + 11, 61)
    exp = ref["values"][f"trimming/{k}/onset"]
    assert on[0] == exp[0]
    close(on[1], exp[1])


@pytest.mark.parametrize("k", EXPOSURES)
def test_support_profile(cohort, surv, ref, k):
    s = cl.lesb(cohort[k].to_numpy(), *surv, site=cohort["site"].to_numpy())
    for col, v in ref["values"][f"support/{k}/profile"].items():
        # the t quantile with non-integer degrees of freedom differs by about 1e-9 between scipy versions
        close(s.table[col].to_numpy(), v, rtol=1e-7 if col.startswith("required") else RTOL)
    for M, p in ref["values"][f"support/{k}/minimum"].items():
        assert s.minimum[float(M)] == p
    for M, p in ref["values"][f"support/{k}/minimum_normal"].items():
        assert s.minimum_normal[float(M)] == p


@pytest.mark.parametrize("k", EXPOSURES)
def test_counterfactual_ladder(cohort, ref, k):
    exp = ref["values"][f"support/{k}/ladder"]
    x = cohort[k].to_numpy()
    xs = x[cl.trim_mask(x, 3)]
    cf = exp["counterfactuals"]
    L = cl.counterfactual_ladder(xs, exp["hr"], cf, uniform=(cf["minimum"], cf["p5"]))
    close(L["impact_fraction"].to_numpy(), exp["impact"])
    close(L["percentile_position"].to_numpy()[:4], exp["rank"])


# --- resampling and simulation: same seeds and call order as the original code ------------------------------
def test_location_bootstrap(cohort, surv, ref):
    n = ref["settings"]["boot"]
    bo = cl.location_bootstrap({k: cohort[k].to_numpy() for k in EXPOSURES}, *surv, site=cohort["site"].to_numpy(),
                               replicates=n, rng=np.random.default_rng(20261207))
    for k in EXPOSURES:
        close(bo[k], ref["values"][f"support/{k}/bootstrap"])


def test_support_simulation(cohort, surv, ref):
    n = ref["settings"]["sim"]
    rng = np.random.default_rng(20261208)
    base = cl.NullBaseline(*surv, censor_age=cohort["censor_age"].to_numpy())
    for name, h in [("Null: no association", None), ("HR 0.80 per IQR between the 5th and 95th percentiles", 0.80),
                    ("HR 1.25 per IQR between the 5th and 95th percentiles", 1.25),
                    ("HR 1.50 per IQR between the 5th and 95th percentiles", 1.50)]:
        for k in EXPOSURES:
            x = cohort[k].to_numpy()
            mk = cl.trim_mask(x, 3)
            xs = x[mk]
            iqr = float(np.subtract(*np.quantile(xs, [0.75, 0.25])))
            rel = (np.ones(x.size) if h is None else
                   base.calibrate(cl.relative_risk(x, h, iqr, clip=tuple(np.quantile(xs, [0.05, 0.95])),
                                                   center=np.median(xs))))
            ps, dm, dl = cl.simulate_minimum_supported(base, x, mk, rel, n, rng, site=cohort["site"].to_numpy())
            exp = ref["values"][f"support/{k}/sim/{name}"]
            close(ps, exp["percentiles"])
            close([dm, dl], [exp["deaths"], exp["deaths_low"]])


def test_trimming_simulation(cohort, surv, ref):
    n = ref["settings"]["sim"]
    rng = np.random.default_rng(20261206)
    base = cl.NullBaseline(*surv, censor_age=cohort["censor_age"].to_numpy())
    en, ex = surv[0], surv[1]
    anchor = cohort["anchor_month"].to_numpy()
    entry_month = anchor - (ex - en) * 12
    scen = [("Null: no association", None, True),
            ("HR 0.80 per IQR in the central range, constant beyond the cut", 0.80, True),
            ("HR 1.25 per IQR in the central range, constant beyond the cut", 1.25, True),
            ("HR 1.50 per IQR in the central range, constant beyond the cut", 1.50, True),
            ("HR 1.05 per IQR, log-linear over the full range", 1.05, False)]
    for name, h, cap in scen:
        for k in EXPOSURES:
            x = cohort[k].to_numpy()
            cal = cl.CalendarExposure(cohort["site"].to_numpy(), anchor, x, 2012 * 12, 2018 * 12 + 11)
            if h is None:
                rel = np.ones(x.size)
            else:
                iqr = float(np.subtract(*np.quantile(x[cl.trim_mask(x, 3)], [0.75, 0.25])))
                clip = (np.quantile(x, 0.03), np.quantile(x, 0.97)) if cap else None
                rel = cl.relative_risk(cal.at_month(), h, iqr, clip=clip)
            ts, dm = cl.simulate_minimum_sufficient(base, rel, n, rng,
                                                    exposure=lambda e_, d_: cal.reanchor(en, entry_month, e_, d_))
            exp = ref["values"][f"trimming/{k}/sim/{name}"]
            close(ts, exp["levels"])
            close(dm, exp["deaths"])
