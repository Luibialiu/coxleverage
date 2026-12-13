"""coxleverage: leverage and support diagnostics for exposure-response Cox analyses.

Two diagnostics, both computed from the score and information of the Cox partial likelihood on the observed risk
sets, without fitting a model and without using the association between exposure and death:

* Trimming leverage diagnostic (:mod:`coxleverage.trimming`): how much of the information on the hazard ratio is
  carried by the extreme exposure groups and by a few locations, and the smallest symmetric trimming at which the
  remaining sample meets a sufficiency criterion; plus an exact decomposition of the one-step estimate by exposure
  range and an accounting of the partial likelihood weight of the extreme groups at a reported coefficient.
* Low-exposure support boundary starting at the 5th percentile (P5-LESB) (:mod:`coxleverage.support`): the lowest
  percentile of exposure at which the risk sets support a reference-group comparison at a stated precision, used
  as a data-supported counterfactual exposure.

Robustness tools (resampling of locations, simulated death processes) are in :mod:`coxleverage.simulate`, and the
comparison of counterfactuals on one exposure distribution in :mod:`coxleverage.counterfactual`.
"""
from ._core import RiskSets, effective_number, grid_interval, min_persistent, trim_mask
from .counterfactual import counterfactual_ladder, ecdf_rank, percentile_bracket, pif_cap, pif_uniform
from .datasets import synthetic_cohort
from .exposure import prob_all_retained_are_deaths, step_onset, within_cell_range
from .simulate import (CalendarExposure, NullBaseline, potential_censoring_age, relative_risk,
                       simulate_minimum_sufficient, simulate_minimum_supported)
from .support import (SupportProfile, brute_information, lesb, location_bootstrap, minimum_supported_percentile,
                      reference_information, required_information, support_profile)
from .trimming import (EXPONENTIAL_RATIO, EXPONENTIAL_SHARE, TrimmingProfile, extreme_group_accounting, leverage,
                       location_concentration, minimum_sufficient_level, onestep_by_range, onestep_decomposition,
                       person_information, trimming_profile)

__version__ = "0.1.0"

__all__ = [
    "RiskSets", "effective_number", "grid_interval", "min_persistent", "trim_mask",
    "counterfactual_ladder", "ecdf_rank", "percentile_bracket", "pif_cap", "pif_uniform",
    "synthetic_cohort", "prob_all_retained_are_deaths", "step_onset", "within_cell_range",
    "CalendarExposure", "NullBaseline", "potential_censoring_age", "relative_risk",
    "simulate_minimum_sufficient", "simulate_minimum_supported",
    "SupportProfile", "brute_information", "lesb", "location_bootstrap", "minimum_supported_percentile",
    "reference_information", "required_information", "support_profile",
    "EXPONENTIAL_RATIO", "EXPONENTIAL_SHARE", "TrimmingProfile", "extreme_group_accounting", "leverage",
    "location_concentration", "minimum_sufficient_level", "onestep_by_range", "onestep_decomposition",
    "person_information", "trimming_profile",
]
