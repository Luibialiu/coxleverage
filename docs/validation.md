# Validation

## Agreement with the original analysis code

The functions in this package were extracted from the analysis code of the accompanying study. That code is not
part of this repository because it contains study-specific paths, variable names and data handling. Before
release, the original code and the package were run on the same simulated cohort (6,000 participants, 1,218
deaths, 120 locations, three exposures) with the same seeds and call order, and every output was compared:

| Component | Comparison groups (each an array of values) |
|---|---|
| Leverage diagnostic over 0% to 10% trimming (share, effective deaths, ratio, observed to expected and expected deaths in the upper group) | 3 exposures x 5 |
| Minimum sufficient trimming level | 3 |
| Number of locations, effective number of locations, top-four share, over 0% to 10% | 3 x 3 |
| One-step decomposition at 0% to 3% (hazard ratio, weights, implied hazard ratios) | 3 x 4 x 3 |
| Accounting at a reported coefficient (weight shares, score split, limiting values, calibration) | 3 x 14 |
| Exposure field (cells and within-cell range; step onset) | 3 x 2 |
| Probability that all retained participants of a location group are deaths | 3 x 2 |
| Simulated death processes for the trimming criterion (5 scenarios; levels and mean deaths) | 3 x 5 x 2 |
| Strata given as raw labels instead of integer codes (simulated exit ages) | 1 |
| Support profile over the 5th to 20th percentile (concentration, information, effective locations, expected deaths, requirement) | 3 x 5 |
| Minimum supported percentile, 5 precision targets, t and normal critical values | 3 x 10 |
| Counterfactual ladder (fractions and percentile positions) | 3 x 2 |
| Location bootstrap | 3 |
| Simulated death processes for the support criterion (4 scenarios; percentiles and deaths) | 3 x 4 x 2 |

Result: 226 comparison groups, maximum relative difference 0: the floating-point results are identical, including
the random streams of the bootstrap and of the simulations. A repeat on two further simulated cohorts of different
size, with missing values, tied death times and a high death rate, gave identical results.

Study-specific descriptions of the original code (for example the classification of exposure windows around a
calendar date in particular provinces) were not carried over; the package keeps the general tools
(`within_cell_range`, `step_onset`, `prob_all_retained_are_deaths`).

The reported hazard ratios used for the accounting and the ladder in these comparisons are illustrative values
(1.20, 1.10, 1.15), not study estimates.

## Frozen values and test suite

The cohort is stored in `tests/data/synthetic_cohort.npz` (simulated, not participant data) and the outputs of the
original code in `tests/data/reference_values.json`. Run `pytest` in the repository root. It checks

- the frozen values for every component above except the probability and the raw-label check, which are covered by
  the property tests below. Relative tolerance is 1e-10 (1e-7 for the required information, because the t quantile
  with non-integer degrees of freedom differs by about 1e-9 between scipy versions); discrete results must match
  exactly. The random streams were found identical with numpy 1.21 to 2.5;
- the reference values of the sufficiency criterion: share 0.428 and ratio 1/9 for an exponential exposure, 0.316
  and 1/3 for a normal exposure; effective deaths equal deaths for a balanced binary exposure;
- identities: per-participant information sums to the information; the decomposition weights sum to 1 and the
  components to the score; the three parts of the score sum to the score; reference-group contributions of
  members and non-members sum to the information;
- an independent death-by-death computation of the reference-group information;
- invariance of the support-based percentile to a log transform, a change of unit and relabelling of locations;
- closed-form answers for 14 constructed cohorts (one risk set, known effective number of locations), including
  cases with no solution;
- ordering of counterfactual fractions, calibration of expected deaths, the number of simulated deaths under the
  null, strata given as labels or codes, a stratum without deaths, reproducibility of simulations and input
  validation.

The test suite runs on every push through GitHub Actions (`.github/workflows/tests.yml`) on Linux, Windows and
macOS.
