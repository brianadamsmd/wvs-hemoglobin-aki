"""
Exploratory (added after the primary results were known): does the association between
postoperative hemoglobin and AKI differ by index operation?

One model: the primary time-varying Cox model (running minimum hemoglobin, starting with the
preoperative value, updated only with values drawn before each interval at risk; primary
covariate set) plus hemoglobin x procedure-group interaction terms. Reported:
  - global Wald test of the 4 interaction terms (full patient-clustered sandwich covariance,
    recomputed and checked against the reported robust SEs), df = 4
  - group-specific HR per 1 g/dL lower hemoglobin derived from the same model
    (main effect + interaction; variance includes their covariance)
  - patients and AKI events in each group

Output (aggregate only): results_v2/20_procedure_interaction.csv

Run: ~/.venvs/wvs_v2/bin/python "python script/analysis_v2_procedure_interaction.py"
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, utils
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_v2_temporal as temporal  # noqa: E402

OUT = temporal.OUT
GROUPS = [("Open aortic", None), ("EVAR", "pg_evar"), ("Open peripheral bypass", "pg_bypass"),
          ("Carotid (CEA/CAS)", "pg_carotid"), ("Peripheral endovascular", "pg_pvi")]
COVS = ["icu_so_far", "rbc_so_far", "vaso_so_far", "log_map65_so_far", "age", "male", "baseline_cr",
        "nonelective", "charlson", "hx_chf", "hx_ckd", "pg_evar", "pg_bypass", "pg_carotid", "pg_pvi"]


def robust_covariance(cph, df):
    """Full patient-clustered sandwich covariance matrix.

    lifelines stores only the model-based (naive) matrix in variance_matrix_; the robust
    estimator is used solely for the reported standard errors. It is recomputed here from the
    same internals and verified against those reported robust standard errors."""
    X, T, E, W, _, _, _ = cph._preprocess_dataframe(df)
    X_norm = pd.DataFrame(utils.normalize(X.values, cph._norm_mean.values, cph._norm_std.values),
                          index=X.index, columns=X.columns)
    V = pd.DataFrame(cph._compute_sandwich_estimator(X_norm, T, E, W), index=X.columns, columns=X.columns)
    se = np.sqrt(np.diag(V))
    assert np.allclose(se, cph.standard_errors_.reindex(X.columns).to_numpy(), rtol=1e-6), \
        "recomputed robust variance does not reproduce the reported robust standard errors"
    return V


def main():
    d = temporal.load()
    aki = temporal.aki_summary(d["kdigo"])
    long, _ = temporal.time_varying_cox(d, aki, return_long=True)
    inter = []
    for _, col in GROUPS[1:]:
        long[f"x_{col}"] = long["hgb_dec"] * long[col]
        inter.append(f"x_{col}")
    cols = ["hgb_dec", *inter, *COVS]
    df = long[cols + ["subject_id", "start", "stop", "event"]]
    cph = CoxPHFitter().fit(df, duration_col="stop", event_col="event", entry_col="start",
                            cluster_col="subject_id", robust=True)
    b = cph.params_
    V = robust_covariance(cph, df)
    bi = b[inter].to_numpy()
    Vi = V.loc[inter, inter].to_numpy()
    chi2 = float(bi @ np.linalg.solve(Vi, bi))
    p_global = float(stats.chi2.sf(chi2, df=len(inter)))

    last = long.sort_values("stop").groupby("id").tail(1)
    rows = []
    for name, col in GROUPS:
        if col is None:
            est = b["hgb_dec"]
            var = V.loc["hgb_dec", "hgb_dec"]
            in_g = last[[c for _, c in GROUPS[1:]]].sum(axis=1) == 0
        else:
            x = f"x_{col}"
            est = b["hgb_dec"] + b[x]
            var = V.loc["hgb_dec", "hgb_dec"] + V.loc[x, x] + 2 * V.loc["hgb_dec", x]
            in_g = last[col] == 1
        se = np.sqrt(var)
        rows.append({"group": name, "admissions": int(in_g.sum()), "events": int(last.loc[in_g, "event"].sum()),
                     "HR": np.exp(est), "CI_low": np.exp(est - 1.96 * se), "CI_high": np.exp(est + 1.96 * se),
                     "p": float(2 * stats.norm.sf(abs(est / se)))})
    rows.append({"group": "Global interaction test (4 df)", "admissions": int(len(last)),
                 "events": int(last.event.sum()), "HR": np.nan, "CI_low": np.nan, "CI_high": np.nan,
                 "p": p_global, "chi2": chi2})
    out = pd.DataFrame(rows)
    for c in ["HR", "CI_low", "CI_high"]:
        out[c] = out[c].round(2)
    out["p"] = out["p"].round(4)
    out["chi2"] = out.get("chi2").round(2)
    out.to_csv(OUT / "20_procedure_interaction.csv", index=False)
    return out


if __name__ == "__main__":
    print(main().to_string(index=False))
