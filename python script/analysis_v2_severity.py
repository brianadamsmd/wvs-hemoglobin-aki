"""
Exploratory (added after the primary results were known): does postoperative hemoglobin,
measured before the outcome, predict SEVERE acute kidney injury?

Outcomes (first time reached, hours from time zero, within 7 days):
  stage2plus   first KDIGO stage >= 2 (stage 1 patients remain at risk until they progress)
  stage3       first KDIGO stage 3 (includes RRT)
  rrt          first renal replacement therapy start
  progression  stage >= 2 among patients whose first detected AKI was stage 1, at risk from
               stage 1 detection (delayed entry)

Exposures use only draws strictly before each risk interval (same machinery as the primary
analyses, analysis_v2_anemia_burden.build_long). Specifications:
  running nadir             lowest postoperative hemoglobin so far
  + number of draws         running nadir adjusted for log(1 + draws so far); a running minimum
                            falls mechanically with more sampling
  most recent hemoglobin    last value before the interval (not affected by draw count)
  nadir before first AKI    lowest value drawn before the first detection of any-stage AKI (also
                            adjusted for the number of draws before detection)
  burden                    days below 7 and 8 g/dL, area below 9 g/dL, 24-h decline (and lagged)
Adjustment: primary covariate set for stage 2-3 (enough events); reduced set (age, baseline
creatinine, open aortic repair, nonelective) for stage 3, RRT, and progression.

Also, among admissions with AKI: lowest and most recent hemoglobin drawn before AKI detection vs
reaching stage 2-3, stage 3, RRT, or progression (logistic; adjusted for hours to detection and,
separately, the number of draws before detection).

Output (aggregate only): results_v2/19_severity_outcomes.csv

Run: ~/.venvs/wvs_v2/bin/python "python script/analysis_v2_severity.py"
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from lifelines import CoxPHFitter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_v2_anemia_burden as burden  # noqa: E402
import analysis_v2_temporal as temporal  # noqa: E402

warnings.filterwarnings("ignore")
OUT = temporal.OUT
HORIZON = temporal.HORIZON
FULL = burden.STATIC + burden.TIME_VARYING
REDUCED = ["age", "baseline_cr", "open_aortic", "nonelective"]

SPECS = [  # (key, exposure column, extra covariates, uses lagged data, label)
    ("nadir", "hgb_dec", [], False, "Lowest hemoglobin so far, per 1 g/dL lower"),
    ("nadir_draws", "hgb_dec", ["log_draws"], False, "Lowest hemoglobin so far, adjusted for number of draws"),
    ("recent", "hgb_cur_dec", [], False, "Most recent hemoglobin, per 1 g/dL lower"),
    ("pre_aki", "hgb_dec_preAKI", [], False, "Lowest hemoglobin before first AKI detection, per 1 g/dL lower"),
    ("pre_aki_draws", "hgb_dec_preAKI", ["log_draws_preAKI"], False,
     "Lowest hemoglobin before first AKI detection, adjusted for number of draws before detection"),
    ("below7", "hrs_below7", [], False, "Days below 7 g/dL"),
    ("below8", "hrs_below8", [], False, "Days below 8 g/dL"),
    ("area9", "area_below9", [], False, "Area below 9 g/dL (g/dL x day)"),
    ("decline", "decline_24h", [], False, "24-hour decline, per 1 g/dL fall"),
    ("decline_lag", "decline_24h", [], True, "24-hour decline, lagged 24 hours"),
]


def first_time(kdigo, stage):
    k = kdigo[(kdigo.hrs > 0) & (kdigo.hrs <= HORIZON) & (kdigo.kdigo_stage >= stage)]
    return k.groupby("hadm_id").hrs.min()


def rrt_time():
    with temporal.psycopg.connect(temporal.DSN) as con:
        r = temporal.read(con, "SELECT hadm_id, rrt_start_hrs::float8 AS hrs FROM wvs_v2.rrt_events")
    r = r[(r.hrs > 0) & (r.hrs <= HORIZON)]
    return r.groupby("hadm_id").hrs.min()


def as_aki(series):
    return series.rename("aki_onset_hrs").to_frame()


def add_columns(L, hg, s1):
    L["hgb_dec"] = -L["running_nadir"]
    L["open_aortic"] = 1 - L[["pg_evar", "pg_bypass", "pg_carotid", "pg_pvi"]].sum(axis=1)
    L["log_draws"] = np.log1p(L["n_hgb_so_far"])
    pre, cur, npre = np.full(len(L), np.nan), np.full(len(L), np.nan), np.zeros(len(L))
    for i, (hid, s) in enumerate(zip(L.id.to_numpy(), L.start.to_numpy())):
        if hid not in hg:
            continue
        ta, va = hg[hid]
        k = np.searchsorted(ta, min(s, s1.get(hid, np.inf)), side="left")   # draws before s and before AKI
        npre[i] = k
        if k:
            pre[i] = -va[:k].min()
        k = np.searchsorted(ta, s, side="left")
        if k:
            cur[i] = -va[k - 1]
    L["hgb_dec_preAKI"], L["hgb_cur_dec"], L["log_draws_preAKI"] = pre, cur, np.log1p(npre)
    return L


def restrict_from(L, entry):
    """Keep follow-up after `entry` (per admission) with delayed entry at that time."""
    L = L[L.id.isin(entry.index)].copy()
    L["entry"] = L.id.map(entry)
    L = L[L.stop > L.entry]
    L["start"] = np.maximum(L.start, L.entry)
    return L[L.stop > L.start].drop(columns="entry")


def fit(L, exposure, covs):
    df = L.dropna(subset=[exposure, *covs])
    cph = CoxPHFitter().fit(df[[exposure, *covs, "subject_id", "start", "stop", "event"]],
                            duration_col="stop", event_col="event", entry_col="start",
                            cluster_col="subject_id", robust=True)
    s = cph.summary.loc[exposure]
    return {"HR": s["exp(coef)"], "CI_low": s["exp(coef) lower 95%"], "CI_high": s["exp(coef) upper 95%"],
            "p": s["p"], "admissions": df.id.nunique(), "events": int(df.event.sum())}


def count_7d(d, times):
    """Descriptive count (no model): admissions with a postoperative hemoglobin within 7 days, and how
    many of them reached the outcome within 7 days."""
    h = d["hgb"][(d["hgb"].hrs > 0) & (d["hgb"].hrs <= HORIZON)].hadm_id.unique()
    ids = d["cohort"].hadm_id[d["cohort"].hadm_id.isin(h)]
    return {"HR": np.nan, "CI_low": np.nan, "CI_high": np.nan, "p": np.nan,
            "admissions": int(len(ids)), "events": int(ids.isin(times.index).sum())}


def among_aki(d, s1, s2, s3, rrt, prog_entry):
    """Among admissions with AKI and >=1 hemoglobin before detection: does hemoglobin drawn before
    the injury predict its severity? Logistic, reduced covariates + hours to detection."""
    c = d["cohort"].set_index("hadm_id").loc[s1.index].copy()
    c["s1"] = s1
    h = d["hgb"].merge(s1.rename("s1"), left_on="hadm_id", right_index=True)
    pre = h[h.hrs < h.s1].sort_values("hrs").groupby("hadm_id")
    c["hgb_dec"], c["last_dec"], c["log_n"] = -pre.hgb.min(), -pre.hgb.last(), np.log1p(pre.size())
    c = c[c.hgb_dec.notna()].copy()
    c["open_aortic"] = (c.proc_group == "Open aortic").astype(int)
    base = " + ".join(REDUCED) + " + s1"
    outs = [("stage2plus", "KDIGO stage 2-3", c, c.index.isin(s2.index)),
            ("stage3", "KDIGO stage 3", c, c.index.isin(s3.index)),
            ("rrt", "Renal replacement therapy", c, c.index.isin(rrt.index))]
    p = c[c.index.isin(prog_entry.index)].copy()
    outs.append(("progression", "Progression from stage 1 to stage 2-3", p, p.index.isin(s2.index)))
    rows = []
    for key, name, df, y in outs:
        df = df.assign(y=y.astype(int))
        for spec, expo, extra, label in [
                ("aki_lowest", "hgb_dec", "", "Among AKI: lowest hemoglobin before detection"),
                ("aki_lowest_draws", "hgb_dec", " + log_n", "Among AKI: lowest before detection, adjusted for number of draws"),
                ("aki_recent_draws", "last_dec", " + log_n", "Among AKI: most recent before detection, adjusted for number of draws")]:
            f = smf.logit(f"y ~ {expo} + {base}{extra}", data=df).fit(
                disp=False, cov_type="cluster", cov_kwds={"groups": df.subject_id.to_numpy()})
            ci = f.conf_int().loc[expo]
            rows.append({"outcome_key": key, "outcome": name, "spec": spec, "model": label,
                         "adjustment": "reduced + hours to detection", "measure": "OR",
                         "HR": np.exp(f.params[expo]), "CI_low": np.exp(ci[0]), "CI_high": np.exp(ci[1]),
                         "p": f.pvalues[expo], "admissions": int(f.nobs), "events": int(df.y.sum()),
                         "not_at_risk": 0})
    return rows


def main():
    d = temporal.load()
    k = d["kdigo"]
    s1, s2, s3, rrt = first_time(k, 1), first_time(k, 2), first_time(k, 3), rrt_time()
    hg = {h: (g.hrs.to_numpy(), g.hgb.to_numpy())
          for h, g in d["hgb"][d["hgb"].hrs <= HORIZON].sort_values(["hadm_id", "hrs"]).groupby("hadm_id")}
    # Progression: first detected AKI was stage 1 (stage >= 2 reached strictly later, or never)
    prog_entry = s1[~s1.index.isin(s2[s2 <= s1.reindex(s2.index)].index)]
    prog_events = s2[s2.index.isin(prog_entry.index)]

    outcomes = [
        ("anyaki", "Any AKI (reference; same outcome as the primary model)", s1, FULL, None),
        ("stage2plus", "KDIGO stage 2-3", s2, FULL, None),
        ("stage3", "KDIGO stage 3", s3, REDUCED, None),
        ("rrt", "Renal replacement therapy", rrt, REDUCED, None),
        ("progression", "Progression from stage 1 to stage 2-3", prog_events, REDUCED, prog_entry),
    ]
    rows = []
    for key, name, times, covs, entry in outcomes:
        print(f"  {name} ...", flush=True)
        L, skipped = burden.build_long(d, as_aki(times))
        Lg, _ = burden.build_long(d, as_aki(times), lag=burden.LAG_HRS)
        L, Lg = add_columns(L, hg, s1), add_columns(Lg, hg, s1)
        if entry is not None:
            L, Lg = restrict_from(L, entry), restrict_from(Lg, entry)
        adj = "full" if covs is FULL else "reduced"
        for skey, expo, extra, lagged, label in SPECS:
            r = fit(Lg if lagged else L, expo, covs + extra)
            rows.append({"outcome_key": key, "outcome": name, "spec": skey, "model": label, "adjustment": adj,
                         "measure": "HR", **r, "not_at_risk": skipped})
        if entry is None:
            rows.append({"outcome_key": key, "outcome": name, "spec": "count_7d",
                         "model": "Count: reached the outcome within 7 days (no model)", "adjustment": "",
                         "measure": "", **count_7d(d, times), "not_at_risk": 0})

    # 48-hour landmark: AKI-free at 48 h -> stage >= 2 from 48 h to day 7
    lm, _ = temporal.landmark_cohort(d, as_aki(s1), 48)
    lm_sev = int(lm.hadm_id.map(s2).between(48.0001, HORIZON).sum())
    lm_rrt = int(lm.hadm_id.map(rrt).between(48.0001, HORIZON).sum())
    lm["y"] = lm.hadm_id.map(s2).between(48.0001, HORIZON).astype(int)
    lm["open_aortic"] = (lm.proc_group == "Open aortic").astype(int)
    f = smf.logit("y ~ hgb_dec + " + " + ".join(REDUCED), data=lm).fit(
        disp=False, cov_type="cluster", cov_kwds={"groups": lm.subject_id.to_numpy()})
    ci = f.conf_int().loc["hgb_dec"]
    rows.append({"outcome_key": "stage2plus", "outcome": "KDIGO stage 2-3", "spec": "landmark48",
                 "model": f"48-h landmark, AKI-free at 48 h (logistic OR; RRT events after 48 h: {lm_rrt})",
                 "adjustment": "reduced", "measure": "OR", "HR": np.exp(f.params["hgb_dec"]), "CI_low": np.exp(ci[0]),
                 "CI_high": np.exp(ci[1]), "p": f.pvalues["hgb_dec"], "admissions": len(lm), "events": lm_sev,
                 "not_at_risk": 0})

    rows += among_aki(d, s1, s2, s3, rrt, prog_entry)
    out = pd.DataFrame(rows)
    for c in ["HR", "CI_low", "CI_high"]:
        out[c] = out[c].round(2)
    out["p"] = out["p"].round(4)
    out.to_csv(OUT / "19_severity_outcomes.csv", index=False)
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 250, "display.max_rows", 200)
    print(main().drop(columns=["outcome_key", "spec"]).to_string(index=False))
