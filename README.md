# coxleverage

Leverage and support diagnostics for exposure-response Cox analyses.

`coxleverage` answers two questions that arise when a Cox model relates a skewed environmental exposure to death:

1. **Do a handful of extreme exposures, or a few locations, carry most of the information on the hazard ratio, and
   how much symmetric trimming makes the remaining sample adequate?** (trimming leverage diagnostic,
   `coxleverage.trimming`)
2. **Down to which low exposure do the data support a comparison, so that a counterfactual exposure is not an
   extrapolation?** (low-exposure support boundary starting at the 5th percentile, P5-LESB, `coxleverage.support`)

Both diagnostics are computed from the score and Fisher information of the Cox partial likelihood on the observed
risk sets (age time scale, left truncation at entry, strata, Breslow ties), evaluated at a fixed hazard ratio:
**no regression model is fitted**, and the criteria use exposure, the risk-set structure and event times only,
never the association between exposure and death. The package complements, and does not replace, your Cox model.

## Installation

From GitHub:

```bash
pip install "git+https://github.com/YOUR-GITHUB-NAME/coxleverage.git@v0.1.0"
```

From a local copy of the repository:

```bash
pip install .
```

Requirements: Python 3.9 or later, numpy, pandas, scipy.

## Quick start

```python
import coxleverage as cl

df = cl.synthetic_cohort()            # simulated cohort shipped with the package; use your own data instead
surv = (df["entry_age"], df["exit_age"], df["death"], df["sex"])   # entry, exit, event, strata

# 1. Trimming leverage diagnostic over 0% to 6% trimming at each end
prof = cl.trimming_profile(df["x"], *surv, site=df["site"], levels=range(0, 7))
print(prof.table[["level", "share", "eff_death_ratio", "eff_locations", "criterion_met"]].round(3))
print("Minimum sufficient trimming lies in the interval (% at each end):", prof.interval)

# 2. Low-exposure support boundary in the sample trimmed by 3% at each end
lesb = cl.lesb(df["x"], *surv, site=df["site"], trim_pct=3, M=1.25)
p = lesb.extra["support_based_percentile"]
if p is None:
    print("Insufficient support: no percentile from the 5th to the 20th meets the criterion")
else:
    print("Support-based percentile:", p, "at", round(lesb.extra["concentration"], 3))

    # 3. Compare counterfactual exposures on the same distribution and log-linear hazard ratio
    xs = df["x"][lesb.extra["mask"]]
    print(cl.counterfactual_ladder(xs, hr_per_iqr=1.10,
                                   counterfactuals={"5th percentile": xs.quantile(0.05),
                                                    "support-based": lesb.extra["concentration"]}))
```

`examples/quickstart.py` runs this code; `examples/full_workflow.py` runs every diagnostic, including the
robustness analyses, on a CSV file with one row per participant.

## Data

One row per participant with:

| Argument | Meaning |
|---|---|
| `entry`, `exit` | age (or time) at entry and at death or censoring; `exit > entry` |
| `event` | 1 death, 0 censored |
| `strata` | stratum of the baseline hazard (for example sex); optional |
| `site` | location that assigns the exposure (for example county of residence); needed for location summaries and P5-LESB |
| `x` | exposure on the scale used in the Cox model (the trimming diagnostic depends on this scale; the support criterion depends on ranks only) |
| `censor_age` | age at which follow-up would have ended had the participant survived; needed only for simulated death processes (`potential_censoring_age` computes it from death dates) |

## What is in the package

| Module | Main functions |
|---|---|
| `trimming` | `leverage`, `trimming_profile`, `minimum_sufficient_level`, `location_concentration`, `person_information`, `onestep_by_range`, `onestep_decomposition`, `extreme_group_accounting` |
| `support` | `lesb`, `support_profile`, `minimum_supported_percentile`, `required_information`, `location_bootstrap` |
| `simulate` | `NullBaseline`, `potential_censoring_age`, `relative_risk`, `CalendarExposure`, `simulate_minimum_sufficient`, `simulate_minimum_supported` |
| `counterfactual` | `counterfactual_ladder`, `pif_cap`, `pif_uniform`, `ecdf_rank` |
| `exposure` | `within_cell_range`, `step_onset`, `prob_all_retained_are_deaths` |

The definitions and formulas are in [`docs/methods.md`](docs/methods.md).

## Validation

The functions were extracted from the analysis code of the accompanying study. On a simulated cohort, the package
gives results identical to that code (226 comparison groups covering the diagnostics, the resampling and the
simulations; maximum relative difference 0). The test suite (`pytest`) checks these frozen values and properties
that hold for any data: the exponential and normal reference values of the criterion, exact decomposition identities, an
independent death-by-death computation of the information, invariance to strictly increasing transformations and
location relabelling, and closed-form answers for constructed cohorts. See [`docs/validation.md`](docs/validation.md).

No participant data are included in this repository.

## Citation

If you use `coxleverage`, please cite the software (see `CITATION.cff`; GitHub shows a "Cite this repository"
button) and the accompanying article (reference to be added on publication).

## License

MIT (see `LICENSE`).
