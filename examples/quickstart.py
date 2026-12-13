"""Quick start: the code shown in README.md (runs on the simulated cohort shipped with the package)."""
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
