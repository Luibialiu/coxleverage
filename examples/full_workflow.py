"""Run every diagnostic on one exposure and write the results as CSV tables.

Usage
    python full_workflow.py                                    # simulated cohort shipped with the package
    python full_workflow.py --csv mydata.csv --exposure pm25 --entry age_in --exit age_out \
        --event died --strata sex --site county --censor age_end --hr 1.20 --out results

The CSV has one row per participant. --censor names the column with the age at which follow-up would have ended
had the participant survived (see coxleverage.potential_censoring_age); it is needed only for --sim. --hr is the
reported hazard ratio per IQR of the trimmed sample (for example the primary Cox estimate); it is used only by the
accounting and the counterfactual comparison. --boot and --sim set the number of bootstrap replicates and of
simulated death processes per scenario (0 skips them).

Keep --out outside a folder that you publish: the tables are computed from your data.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import coxleverage as cl


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv")
    ap.add_argument("--exposure", default="x")
    ap.add_argument("--entry", default="entry_age")
    ap.add_argument("--exit", default="exit_age")
    ap.add_argument("--event", default="death")
    ap.add_argument("--strata", default="sex")
    ap.add_argument("--site", default="site")
    ap.add_argument("--censor", default="censor_age")
    ap.add_argument("--hr", type=float, default=1.10)
    ap.add_argument("--trim", type=float, default=3.0)
    ap.add_argument("--M", type=float, default=1.25)
    ap.add_argument("--boot", type=int, default=20)
    ap.add_argument("--sim", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="coxleverage_results")
    a = ap.parse_args(argv)
    df = pd.read_csv(a.csv) if a.csv else cl.synthetic_cohort()
    if a.sim and a.censor not in df.columns:
        raise SystemExit(f"--sim needs the column '{a.censor}' (potential end of follow-up); see --help, or use --sim 0")
    df = df.dropna(subset=[c for c in (a.exposure, a.entry, a.exit, a.event, a.strata, a.site) if c])
    x = df[a.exposure].to_numpy(float)
    surv = (df[a.entry].to_numpy(float), df[a.exit].to_numpy(float), df[a.event].to_numpy(int),
            df[a.strata].to_numpy() if a.strata else None)
    site = df[a.site].to_numpy()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    print(f"{len(df):,} participants, {int(surv[2].sum()):,} deaths, {len(np.unique(site))} locations")

    # 1. trimming leverage diagnostic
    prof = cl.trimming_profile(x, *surv, site=site, levels=range(0, 11))
    prof.table.to_csv(out / "1_trimming_profile.csv", index=False)
    print("1. minimum sufficient trimming level lies in", prof.interval, "(% at each end)")

    # 2. exact decomposition of the one-step estimate, 0% to the analysis trimming
    rows = []
    for t in range(0, int(a.trim) + 1):
        o = cl.onestep_by_range(x, *surv, trim_pct=t, cut_pct=a.trim)
        rows.append(dict(level=t, hr_onestep=o["hr_onestep"], weight_below=o["weights"][0],
                         weight_central=o["weights"][1], weight_above=o["weights"][2],
                         hr_central=o["hr_implied"][1], hr_above=o["hr_implied"][2]))
    pd.DataFrame(rows).to_csv(out / "2_onestep_decomposition.csv", index=False)

    # 3. accounting of the extreme groups at the reported coefficient
    acc = cl.extreme_group_accounting(x, *surv, hr_per_iqr=a.hr, extreme_pct=a.trim)
    pd.Series({k: v for k, v in acc.items() if np.isscalar(v)}).to_csv(out / "3_extreme_group_accounting.csv")
    print(f"3. upper group: {100 * acc['upper_risk_set_share']:.2f}% of risk sets, "
          f"{100 * acc['upper_weight_share']:.1f}% of the partial likelihood weight")

    # 4. low-exposure support boundary
    s = cl.lesb(x, *surv, site=site, trim_pct=a.trim, M=a.M)
    s.table.to_csv(out / "4_support_profile.csv", index=False)
    print("4. support-based percentile:", s.extra["support_based_percentile"], "interval", s.extra["interval"],
          "concentration", s.extra["concentration"])
    mk = s.extra["mask"]
    xs = x[mk]

    # 5. robustness of the support-based percentile
    if a.boot:
        b = cl.location_bootstrap(x, *surv, site=site, replicates=a.boot, rng=rng, trim_pct=a.trim, M=a.M)
        p0 = s.extra["support_based_percentile"]
        print(f"5. location bootstrap ({a.boot}): same {100 * np.mean(b == p0):.1f}%, within one "
              f"{100 * np.mean(np.abs(b - p0) <= 1):.1f}%, insufficient {100 * np.mean(np.isnan(b)):.1f}%")
        pd.DataFrame({"support_based_percentile": b}).to_csv(out / "5_location_bootstrap.csv", index=False)
    if a.sim:
        base = cl.NullBaseline(*surv, censor_age=df[a.censor].to_numpy(float))
        iqr = float(np.subtract(*np.quantile(xs, [0.75, 0.25])))
        rows = []
        for h in (None, 0.80, 1.25, 1.50):
            rel = np.ones(x.size) if h is None else base.calibrate(
                cl.relative_risk(x, h, iqr, clip=tuple(np.quantile(xs, [0.05, 0.95])), center=np.median(xs)))
            ps, dm, dl = cl.simulate_minimum_supported(base, x, mk, rel, a.sim, rng, site=site, M=a.M)
            rows.append(dict(hr_per_iqr=h or 1.0, median=np.nanmedian(ps), p2_5=np.nanpercentile(ps, 2.5),
                             p97_5=np.nanpercentile(ps, 97.5), deaths=dm, deaths_at_or_below_p10=dl))
        pd.DataFrame(rows).to_csv(out / "6_simulated_death_processes.csv", index=False)
        print("6. simulated death processes written")

    # 7. counterfactual ladder
    cf = {"minimum": xs.min(), "5th percentile": np.quantile(xs, 0.05)}
    if s.extra["concentration"] is not None:
        cf["support-based percentile"] = s.extra["concentration"]
    lad = cl.counterfactual_ladder(xs, a.hr, cf, uniform=(cf["minimum"], cf["5th percentile"]))
    lad.to_csv(out / "7_counterfactual_ladder.csv", index=False)
    print("7. counterfactual ladder written; all tables in", out.resolve())


if __name__ == "__main__":
    main()
