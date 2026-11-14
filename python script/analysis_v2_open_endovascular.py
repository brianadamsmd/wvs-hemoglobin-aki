"""
Exploratory (added after the primary results were known): is the
association between postoperative hemoglobin and AKI present after open repair but diluted by
endovascular cases?

Strata (index operation, by approach):
  Open          open aortic repair, open lower-extremity bypass, carotid endarterectomy
  Open aortic   open aortic repair only (subset of Open)
  Endovascular  EVAR, endovascular iliac/peripheral aneurysm repair, carotid stenting,
                peripheral endovascular intervention
Separate models are fitted in each stratum (all covariate effects stratum-specific), adjusted for
the primary covariate set with the procedure-group indicators that vary within the stratum.

Time-varying Cox (same counting-process data as the primary model; exposure from draws strictly
before each interval, starting with the preoperative value):
  nadir          running minimum hemoglobin (primary specification)
  nadir_draws    running minimum + log(1 + postoperative draws so far); a running minimum falls
                 mechanically with more sampling
  recent         most recent hemoglobin (preoperative value before the first postoperative draw)
Also the 48-hour landmark logistic model (not fitted when a stratum has fewer than 20 events,
i.e. open aortic repair alone).
Difference between strata: z test of the difference in log hazard ratios between the separately
fitted strata (admissions do not overlap; patients with admissions in both strata are counted).

Output (aggregate only): results_v2/23_open_vs_endovascular.csv

Run: ~/.venvs/wvs_v2/bin/python "python script/analysis_v2_open_endovascular.py"
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_v2_procedure_interaction as interaction  # noqa: E402
import analysis_v2_temporal as temporal  # noqa: E402

OUT = temporal.OUT
OPEN = {"OPEN_AORTIC", "OPEN_LE_BYPASS", "CEA"}
BASE = [c for c in interaction.COVS if not c.startswith("pg_")]
STRATA = [  # name, selector on the long data, procedure indicators that vary within the stratum
    ("All admissions", lambda L: L.index == L.index, ["pg_evar", "pg_bypass", "pg_carotid", "pg_pvi"]),
    ("Open", lambda L: L.endo == 0, ["pg_bypass", "pg_carotid"]),
    ("Open aortic", lambda L: L.open_aortic == 1, []),
    ("Endovascular", lambda L: L.endo == 1, ["pg_carotid", "pg_pvi"]),
]
SPECS = [("nadir", "hgb_dec", [], "Lowest hemoglobin so far (primary)"),
         ("nadir_draws", "hgb_dec", ["log_draws"], "Lowest hemoglobin so far, adjusted for number of draws"),
         ("recent", "hgb_cur_dec", [], "Most recent hemoglobin")]
MIN_EVENTS = 20   # logistic models with the full covariate set are not fitted below this
COMPARISONS = [("Open", "Endovascular"), ("Open aortic", "Endovascular")]


def build_long(d, aki):
    long, _ = temporal.time_varying_cox(d, aki, return_long=True)
    cat = d["cohort"].set_index("hadm_id").index_category
    long["endo"] = (~long.id.map(cat).isin(OPEN)).astype(int)
    long["open_aortic"] = long.id.map(cat).eq("OPEN_AORTIC").astype(int)
    pre = d["cohort"].set_index("hadm_id").preop_hgb
    draws = {k: (g.hrs.to_numpy(), g.hgb.to_numpy())
             for k, g in d["hgb"].sort_values(["hadm_id", "hrs"]).groupby("hadm_id")}
    n_draws, recent = [], []
    for hid, s in zip(long.id.to_numpy(), long.start.to_numpy()):
        t, v = draws.get(hid, (np.array([]), np.array([])))
        k = np.searchsorted(t, s, side="right")        # same rule as the running minimum
        n_draws.append(k)
        recent.append(v[k - 1] if k > 0 else pre.get(hid, np.nan))
    long["log_draws"] = np.log1p(n_draws)
    long["hgb_cur_dec"] = -np.asarray(recent, dtype=float)
    return long


def cox(df, exposure, covs):
    covs = [c for c in [exposure, *covs] if df[c].nunique() > 1]
    m = CoxPHFitter().fit(df[covs + ["subject_id", "start", "stop", "event"]], duration_col="stop",
                          event_col="event", entry_col="start", cluster_col="subject_id", robust=True)
    s = m.summary.loc[exposure]
    return s["coef"], s["se(coef)"]


def row(stratum, method, spec, n, events, est, lo, hi, p, scale):
    return {"stratum": stratum, "method": method, "spec": spec, "admissions": n, "events": events,
            "scale": scale, "estimate": est, "CI_low": lo, "CI_high": hi, "p": p}


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    d = temporal.load()
    aki = temporal.aki_summary(d["kdigo"])
    long = build_long(d, aki)
    rows, coefs = [], {}

    for key, exposure, extra, label in SPECS:
        for name, sel, pg in STRATA:
            sub = long[sel(long)].dropna(subset=[exposure])
            b, se = cox(sub, exposure, extra + BASE + pg)
            coefs[(key, name)] = (b, se)
            rows.append(row(name, "Time-varying Cox", label, sub.id.nunique(), int(sub.event.sum()),
                            np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se),
                            2 * stats.norm.sf(abs(b / se)), "HR"))
        for a, z in COMPARISONS:
            (b1, s1), (b2, s2) = coefs[(key, a)], coefs[(key, z)]
            diff, se = b1 - b2, np.hypot(s1, s2)
            rows.append(row(f"{a} vs {z}", "Difference between strata (ratio of HRs)", label, np.nan, np.nan,
                            np.exp(diff), np.exp(diff - 1.96 * se), np.exp(diff + 1.96 * se),
                            2 * stats.norm.sf(abs(diff / se)), "ratio"))

    # 48-h landmark (logistic; procedure group adjusted within stratum)
    cov_noproc = temporal.COVARIATES.replace(" + C(proc_group, Treatment('Open aortic'))", "")
    cat = d["cohort"].set_index("hadm_id").index_category
    lm, _ = temporal.landmark_cohort(d, aki, temporal.PRIMARY_LANDMARK)
    for method, df, strata in [("48-h landmark logistic", lm, ["All admissions", "Open", "Open aortic", "Endovascular"])]:
        g = df.hadm_id.map(cat)
        sel = {"All admissions": g.notna(), "Open": g.isin(OPEN), "Open aortic": g.eq("OPEN_AORTIC"),
               "Endovascular": g.notna() & ~g.isin(OPEN)}
        for name in strata:
            sub = df[sel[name]]
            if sub.aki_after_L.sum() < MIN_EVENTS:      # too few events for the full covariate set
                rows.append(row(name, method, "Lowest hemoglobin, per 1 g/dL lower", len(sub),
                                int(sub.aki_after_L.sum()), np.nan, np.nan, np.nan, np.nan, "OR"))
                continue
            covs = cov_noproc + (" + C(proc_group)" if sub.proc_group.nunique() > 1 else "")
            _, r = temporal.logit(sub, "hgb_dec", name, covs)
            r = r[0]
            rows.append(row(name, method, "Lowest hemoglobin, per 1 g/dL lower", r["n"], r["events"],
                            r["OR"], r["CI_low"], r["CI_high"], r["p"], "OR"))

    out = pd.DataFrame(rows)
    for col in ["estimate", "CI_low", "CI_high"]:
        out[col] = out[col].round(2)
    out["p"] = out["p"].round(4)
    both = set(long[long.endo == 0].subject_id) & set(long[long.endo == 1].subject_id)
    out["note"] = ""
    out.loc[out.method.str.startswith("Difference"), "note"] = \
        f"{len(both)} patients had admissions in both strata; covariance between strata ignored"
    out.to_csv(OUT / "23_open_vs_endovascular.csv", index=False)
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    print(main().drop(columns="note").to_string(index=False))
