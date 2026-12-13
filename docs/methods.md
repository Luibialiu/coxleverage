# Methods

The two diagnostics are the trimming leverage diagnostic and the low-exposure support boundary starting at the 5th
percentile (P5-LESB).

This document defines every quantity computed by `coxleverage`. Notation: participant *i* has exposure
x<sub>i</sub>, entry age a<sub>i</sub>, exit age e<sub>i</sub>, death indicator δ<sub>i</sub>, stratum
s<sub>i</sub> and location g<sub>i</sub>. Within a stratum, the risk set at a death time *t* is
R(t) = {i : a<sub>i</sub> < t ≤ e<sub>i</sub>} (age time scale, left truncation at entry), n(t) is its size and
d(t) the number of deaths at *t* (Breslow ties). Sums over *t* run over the distinct death times of every stratum.
The exposure enters linearly, as the only covariate.

## 1. Information at a hazard ratio of 1

The score and Fisher information of the partial likelihood (Cox 1975; Andersen and Gill 1982) for the log hazard
ratio at β = 0 are

- U = Σ<sub>deaths</sub> (x<sub>i</sub> − x̄(t<sub>i</sub>)), with x̄(t) the mean exposure of R(t);
- I = Σ<sub>t</sub> d(t) V(t), with V(t) the variance of exposure in R(t).

I does not depend on which participants died, only on exposure, the risk sets and event times. Hazard ratios per
IQR use the IQR of the sample concerned; shares and ratios below do not depend on the unit of exposure (a linear
rescaling), but they do depend on its scale (for example a log transform).

**Per-participant contributions.** I<sub>i</sub> = ∫ 1{i ∈ R(t)} (x<sub>i</sub> − x̄(t))² dH<sub>0</sub>(t),
where H<sub>0</sub> is the null-model (Nelson–Aalen) cumulative hazard; Σ<sub>i</sub> I<sub>i</sub> = I.

## 2. Trimming leverage diagnostic (`coxleverage.trimming`)

**Trimming.** At level τ, participants below the τ-th or above the (100 − τ)-th percentile of the full cohort are
removed (linear interpolation of percentiles; ties at a cut point are kept). All quantities are recomputed in the
retained sample.

**Extreme groups** are the participants below the 3rd or above the 97th percentile of the retained sample (set by
`extreme_pct`).

- **Share of the information carried by the extreme groups**,
  Λ = Σ<sub>t</sub> d(t) Σ<sub>i ∈ R(t), i extreme</sub> (x<sub>i</sub> − x̄(t))² / n(t) / I.
  When exposure in every risk set follows a normal distribution, Λ = 0.316; for an exponential distribution,
  Λ = 0.428. (Λ is a share of the information; the range weights of the decomposition below are a different
  quantity.)
- **Effective number of deaths**, D<sub>eff</sub> = I² / Σ<sub>t</sub> d(t) m<sub>4</sub>(t), where
  m<sub>4</sub>(t) is the fourth central moment of exposure in R(t). D<sub>eff</sub> cannot exceed the number of
  deaths D and equals D for a balanced binary exposure. The ratio ρ = D<sub>eff</sub> / D is 1/3 for a normal and
  1/9 for an exponential exposure (again when every risk set has that distribution).
- **Effective number of locations**, G = (Σ<sub>g</sub> I<sub>g</sub>)² / Σ<sub>g</sub> I<sub>g</sub>², with
  I<sub>g</sub> the sum of I<sub>i</sub> over participants of location *g*: the number of equally informative
  locations that would give the same concentration of information. Also reported: the share of the four most
  informative locations.

**Sufficiency criterion.** A trimming level meets the criterion when Λ ≤ 0.4280 and ρ ≥ 0.1112, the values for an
exponentially distributed exposure (0.42798 and 1/9) rounded to four digits, the ratio upward
(`EXPONENTIAL_SHARE`, `EXPONENTIAL_RATIO`). The *minimum sufficient trimming level* τ\* is the smallest grid level
at which the criterion holds at that level and at every larger grid level. The grid determines it only to within
the interval (τ\* − 1, τ\*], returned as `interval`: the criterion fails at τ\* − 1 and holds from τ\* on. The criterion
uses no information on the association between exposure and death.

**Exact decomposition of the one-step estimate** (`onestep_decomposition`, `onestep_by_range`). Cut points
k<sub>1</sub> < k<sub>2</sub> (in `onestep_by_range`, the 3rd and 97th percentiles of the full cohort by default) split exposure into
components g<sub>r</sub>(x) = clip(x, k<sub>r−1</sub>, k<sub>r</sub>) − k<sub>r−1</sub> that sum to x − min x.
With U<sub>r</sub> the score of g<sub>r</sub> and J<sub>r</sub> = Σ<sub>t</sub> d(t) Cov<sub>R(t)</sub>(x,
g<sub>r</sub>) ≥ 0,

U / I = Σ<sub>r</sub> (J<sub>r</sub> / I) · (U<sub>r</sub> / J<sub>r</sub>), with Σ<sub>r</sub> J<sub>r</sub> = I.

U<sub>r</sub> collects the contrasts of observed with expected deaths above thresholds within range *r*; the
weights J<sub>r</sub> / I depend on exposure, risk sets and event times only. This is the Cox-score counterpart of
the result that a linear regression coefficient is a weighted average of slopes between adjacent points
(Yitzhaki 1996).

**Accounting at a reported coefficient** (`extreme_group_accounting`). With exposure standardized and β the
reported log hazard ratio (for example the primary estimate after trimming, converted from its IQR), on the risk
sets of the full cohort:

- the *partial likelihood weight share* of a group is its share of Σ<sub>R(t)</sub> exp(β x) at each death time,
  averaged over deaths; the *risk-set share* is the same with β = 0; expected deaths in a group are its weight
  share times the number of deaths;
- the score at β splits exactly into deaths in the central group compared with the central weighted mean, the
  shift of the risk-set mean caused by the extreme groups (−W<sub>T</sub>(t) (x̄<sub>T</sub>(t) −
  x̄<sub>C</sub>(t)) for each central death), and deaths in the extreme groups;
- the *limiting value* is the root b of Σ<sub>t</sub> d(t) [E<sub>true</sub>(x | t) − E<sub>b</sub>(x | t)] = 0,
  where the true weights follow β in the central group and are divided by a calibration factor in the named
  extreme groups so that their expected deaths equal the observed deaths (Struthers and Kalbfleisch 1986). It is
  reported as a hazard ratio per IQR of the full cohort.

## 3. Low-exposure support boundary starting at the 5th percentile, P5-LESB (`coxleverage.support`)

The analysis sample is the full cohort after symmetric trimming (default 3% at each end). For a candidate
percentile *p* of the analysis sample with concentration c<sub>p</sub>, the reference group is
R<sub>p</sub> = {x ≤ c<sub>p</sub>}. With q<sub>p</sub>(t) the share of R(t) in the reference group,

- information of the contrast R<sub>p</sub> versus the rest at a hazard ratio of 1:
  I<sub>p</sub> = Σ<sub>t</sub> d(t) q<sub>p</sub>(t) (1 − q<sub>p</sub>(t));
- G<sub>p</sub>: effective number of locations of the reference-group contributions
  I<sub>i</sub> = ∫ 1{i ∈ R(t)} (1 − q<sub>p</sub>(t))² dH<sub>0</sub>(t), i ∈ R<sub>p</sub>, summed by location;
- required information for precision target M (the 95% confidence interval of the reference-group hazard ratio,
  evaluated at a hazard ratio of 1, extends no more than a factor M on either side):
  I<sup>req</sup> = (t<sub>0.975, G<sub>p</sub> − 1</sub> / ln M)² (infinite when G<sub>p</sub> < 2); with
  `critical="normal"` the 97.5th normal percentile 1.96 replaces the t quantile.

*p* is supported when I<sub>p</sub> ≥ I<sup>req</sup>. The search grid starts at the 5th percentile, the starting
point used by the WHO air quality guidelines (2021), and runs to the 20th. The **support-based percentile** is the
smallest grid percentile at which the criterion holds there and at every higher grid percentile; the exact minimum
lies between it and the next lower grid percentile. When no percentile qualifies, the result is `None`
(insufficient support). The criterion depends on exposure ranks, risk sets and event times only: it is invariant
to strictly increasing transformations of exposure, to the unit and to relabelling of locations. With many tied
exposure values the reference group can hold more than *p*% of the sample; the table reports its size
(`n_reference`, `share`).

When every risk set has q<sub>p</sub>(t) ≤ 1/2, I<sub>p</sub> does not decrease as *p* increases; G<sub>p</sub>
need not be monotone, which is why the criterion must hold at every higher percentile.

## 4. Robustness tools (`coxleverage.simulate`, `support.location_bootstrap`)

- **Location bootstrap.** Locations are resampled with replacement and the full selection (trimming, analysis
  sample, percentiles, criterion) is repeated in each replicate.
- **Simulated death processes.** Each replicate keeps entry age, stratum, location and potential end of follow-up
  (the age at which follow-up would have ended had the participant survived; `potential_censoring_age`)
  of every participant and regenerates death times from the stratum-specific Nelson–Aalen cumulative hazard of the
  null model, multiplied by a relative risk (`relative_risk`). `NullBaseline.calibrate` rescales the relative risk
  so that the expected total number of deaths equals that under no association. Exposure is either held at its
  observed value or re-anchored to the simulated month of death through a location-by-month exposure field
  (`CalendarExposure`). The criterion is then re-applied to every replicate.

## 5. Comparing counterfactual exposures (`coxleverage.counterfactual`)

For counterfactual *c*, the population impact fraction of lowering every exposure above *c* to *c* under a
log-linear relative risk exp(βx) is 1 − mean(exp(β min(x, c))) / mean(exp(βx)) (`impact_fraction` in
`counterfactual_ladder`). When risk does not decrease with
exposure above the counterfactual, the fraction cannot increase as *c* increases, so a ladder of counterfactuals
gives ordered fractions. `pif_uniform` averages the fraction over 401 counterfactuals spread evenly between two
concentrations (for example the minimum and the 5th percentile). These fractions compare counterfactuals with
each other on one exposure distribution; they are not burden estimates.

## References

- Andersen PK, Gill RD. Cox's regression model for counting processes: a large sample study. *Ann Stat*
  1982;10:1100–1120.
- Cox DR. Partial likelihood. *Biometrika* 1975;62:269–276.
- Struthers CA, Kalbfleisch JD. Misspecified proportional hazard models. *Biometrika* 1986;73:363–369.
- World Health Organization. *WHO global air quality guidelines*. Geneva: WHO; 2021.
- Yitzhaki S. On using linear regressions in welfare economics. *J Bus Econ Stat* 1996;14:478–486.
