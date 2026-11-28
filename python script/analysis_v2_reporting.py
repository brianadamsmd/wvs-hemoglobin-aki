"""
Reporting items requested by the STROBE and RECORD checklists (added 2026-11-28, after the primary
results were known). No new exposure or outcome is defined; every model reuses the primary data.

  1. Unadjusted estimates (STROBE 16a): the 48-hour landmark logistic model and the time-varying
     Cox model with hemoglobin as the only term (clustered by patient, as in the primary models).
  2. Follow-up (STROBE 14c): time from time zero to the end of follow-up (AKI, discharge, death,
     or day 7) for the analytic cohort, and person-time at risk in the time-varying Cox model.
  3. Missing data (STROBE 12c, 14b): counts for each variable that can be missing.
  4. Changes over the study period (RECORD 19.1):
       - primary models additionally adjusted for the MIMIC-IV anchor year group (the 3-year
         period in which the patient's anchor year falls; dates are shifted, so the group is the
         only calendar information);
       - the time-varying Cox model fitted separately for index operations coded with ICD-9 and
         ICD-10 procedure codes (ICD-10 replaced ICD-9 in US hospitals in October 2015, so the
         coding revision marks the true calendar era), with a z test of the difference.

Output (aggregate only): results_v2/24_reporting_items.csv

Run: ~/.venvs/wvs_v2/bin/python "python script/analysis_v2_reporting.py"
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
import statsmodels.formula.api as smf
from lifelines import CoxPHFitter
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_v2_temporal as temporal  # noqa: E402

OUT = temporal.OUT
COX_COVS = ["icu_so_far", "rbc_so_far", "vaso_so_far", "log_map65_so_far", "age", "male", "baseline_cr",
            "nonelective", "charlson", "hx_chf", "hx_ckd", "pg_evar", "pg_bypass", "pg_carotid", "pg_pvi"]


def extra():
    with psycopg.connect(temporal.DSN) as con:
        return temporal.read(con, """
            SELECT c.hadm_id, c.index_icd_version, p.anchor_year_group, f.preop_lvef_1y::float8 AS preop_lvef_1y,
                   (c.charlson IS NULL)::int AS charlson_missing
            FROM wvs_v2.cohort c JOIN mimiciv_hosp.patients p USING (subject_id)
            JOIN wvs_v2.cardiac_flags f USING (hadm_id)""").set_index("hadm_id")


def cox(long, covs, label):
    cols = ["start", "stop", "event", "subject_id", "hgb_dec"] + covs
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cph = CoxPHFitter(penalizer=0.0).fit(long[cols], duration_col="stop", event_col="event",
                                             entry_col="start", cluster_col="subject_id", robust=True)
    s = cph.summary.loc["hgb_dec"]
    return {"item": label, "scale": "HR", "estimate": float(np.exp(s["coef"])),
            "CI_low": float(s["exp(coef) lower 95%"]), "CI_high": float(s["exp(coef) upper 95%"]),
            "p": float(s["p"]), "admissions": int(long.id.nunique()), "events": int(long.event.sum()),
            "_coef": float(s["coef"]), "_se": float(s["se(coef)"])}


def logit(df, rhs, label):
    formula = f"aki_after_L ~ hgb_dec{rhs}"
    df = temporal.model_frame(df, formula)
    fit = smf.logit(formula, data=df).fit(disp=False, cov_type="cluster",
                                          cov_kwds={"groups": df["subject_id"].to_numpy()})
    ci = fit.conf_int().loc["hgb_dec"]
    return {"item": label, "scale": "OR", "estimate": float(np.exp(fit.params["hgb_dec"])),
            "CI_low": float(np.exp(ci[0])), "CI_high": float(np.exp(ci[1])), "p": float(fit.pvalues["hgb_dec"]),
            "admissions": int(fit.nobs), "events": int(fit.model.endog.sum())}


def count(label, n, denom=None, detail=""):
    return {"item": label, "scale": "count", "estimate": float(n),
            "admissions": denom, "detail": detail}


def main():
    d = temporal.load()
    aki = temporal.aki_summary(d["kdigo"])
    x = extra()
    c = d["cohort"].set_index("hadm_id").join(aki).join(x)
    rows = []

    # 1. Unadjusted estimates
    lm, _ = temporal.landmark_cohort(d, aki, temporal.PRIMARY_LANDMARK)
    lm = lm.join(x, on="hadm_id")
    rows.append(logit(lm, "", "Unadjusted: 48-h landmark"))
    long, _ = temporal.time_varying_cox(d, aki, return_long=True)
    long = long.join(x[["index_icd_version", "anchor_year_group"]], on="id")
    rows.append(cox(long, [], "Unadjusted: time-varying Cox"))
    rows.append(cox(long, COX_COVS, "Adjusted (primary, check): time-varying Cox"))

    # 2. Follow-up from time zero (analytic cohort) and person-time at risk (Cox model)
    end = c.end_hrs.astype(float)
    stop = np.minimum(np.minimum(c.aki_onset_hrs.fillna(np.inf), end), temporal.HORIZON).clip(lower=0) / 24
    rows.append({"item": "Follow-up from time zero, days, median (IQR)", "scale": "days",
                 "estimate": float(stop.median()), "CI_low": float(stop.quantile(.25)),
                 "CI_high": float(stop.quantile(.75)), "admissions": len(c),
                 "detail": f"total {stop.sum():.0f} admission-days; follow-up ends at AKI, discharge, death or day 7"})
    risk = (long.stop.astype(float) - long.start.astype(float)) / 24
    per = risk.groupby(long.id).sum()
    rows.append({"item": "Time at risk in the time-varying Cox model, days, median (IQR)", "scale": "days",
                 "estimate": float(per.median()), "CI_low": float(per.quantile(.25)),
                 "CI_high": float(per.quantile(.75)), "admissions": int(per.size),
                 "detail": f"total {risk.sum():.0f} admission-days at risk"})

    # 3. Missing data
    # Postoperative hemoglobin before the end of follow-up: 12_anemia_exposure_distributions.csv (n).
    rows += [
        count("Missing: preoperative hemoglobin", int(c.preop_hgb.isna().sum()), len(c)),
        count("Missing: echocardiographic ejection fraction within 1 year before surgery",
              int(c.preop_lvef_1y.isna().sum()), len(c)),
        count("Missing: Charlson index (no Charlson record)", int(c.charlson_missing.sum()), len(c),
              "comorbidities absent from diagnosis codes are counted as absent"),
        count("Not in Cox model: no hemoglobin before the end of follow-up",
              len(c) - int(long.id.nunique()), len(c)),
        count("Landmark 48 h: no hemoglobin 0-48 h", 2, None, "see 04_landmark_flow.csv"),
        count("Landmark 48 h: ICU care 0-48 h", int(lm.icu_L.sum()), len(lm),
              "MAP, vasopressor and transfusion data are charted only during ICU care"),
    ]

    # 4. Changes over the study period
    period = " + C(anchor_year_group)"
    rows.append(logit(lm, " + " + temporal.COVARIATES + period, "Period-adjusted: 48-h landmark"))
    dummies = pd.get_dummies(long.anchor_year_group, prefix="yr", drop_first=True).astype(int)
    dummies.columns = [f"yr{i}" for i in range(dummies.shape[1])]
    long_p = pd.concat([long, dummies], axis=1)
    rows.append(cox(long_p, COX_COVS + list(dummies.columns), "Period-adjusted: time-varying Cox"))
    by = {}
    for v in (9, 10):
        r = cox(long[long.index_icd_version == v], COX_COVS, f"ICD-{v} coded index operation: time-varying Cox")
        by[v] = r
        rows.append(r)
    z = (by[10]["_coef"] - by[9]["_coef"]) / np.hypot(by[10]["_se"], by[9]["_se"])
    rows.append({"item": "ICD-10 vs ICD-9 (ratio of HRs)", "scale": "ratio",
                 "estimate": float(np.exp(by[10]["_coef"] - by[9]["_coef"])),
                 "CI_low": float(np.exp(by[10]["_coef"] - by[9]["_coef"] - 1.959964 * np.hypot(by[10]["_se"], by[9]["_se"]))),
                 "CI_high": float(np.exp(by[10]["_coef"] - by[9]["_coef"] + 1.959964 * np.hypot(by[10]["_se"], by[9]["_se"]))),
                 "p": float(2 * stats.norm.sf(abs(z))), "detail": "z test; patients with admissions in both strata ignored"})
    for v in (9, 10):
        rows.append(count(f"Admissions with an ICD-{v} coded index operation", int((c.index_icd_version == v).sum()),
                          len(c), f"AKI {int(c.loc[c.index_icd_version == v].aki_onset_hrs.notna().sum())}"))

    out = pd.DataFrame(rows).drop(columns=["_coef", "_se"], errors="ignore")
    for col in ["estimate", "CI_low", "CI_high"]:
        out[col] = out[col].round(2)
    out["p"] = out["p"].map(lambda p: "" if pd.isna(p) else ("<.001" if p < .001 else f"{p:.4f}"))
    out.to_csv(OUT / "24_reporting_items.csv", index=False)
    print(out.to_string(index=False))
    return out


if __name__ == "__main__":
    main()
