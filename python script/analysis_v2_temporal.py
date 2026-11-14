"""
WVS v2: temporally gated analysis of postoperative nadir hemoglobin and
KDIGO creatinine-defined AKI after major vascular surgery (MIMIC-IV).

Input : wvs_v2 schema built by SQL Scripts/WVS_v2_temporal_pipeline.sql
Output: aggregate tables only, written to results_v2/ (no patient-level rows
        leave the database, in keeping with the PhysioNet DUA).

Run:
    ~/.venvs/wvs_v2/bin/python "python script/analysis_v2_temporal.py"

Unit of analysis = admission; repeat admissions are retained and all models
use standard errors clustered by patient. MAP, vasopressor and transfusion
data exist only while a patient is in the ICU, so every model also adjusts for
whether the patient was in the ICU during the exposure window.

Analyses
  1. Primary - landmark design. Exposure = nadir hemoglobin during the first
     48 postoperative hours (t0 = end of the index operation). Patients with
     AKI already present by 48 h, or who died/left hospital before 48 h, are
     excluded. Outcome = new KDIGO creatinine AKI from 48 h to day 7, and the
     highest KDIGO stage reached in that window. Every covariate is measured
     before the landmark, so exposure precedes outcome by design.
  2. Time-varying Cox model - the running nadir hemoglobin (updated only with
     values drawn before each moment at risk) predicting time to AKI onset.
"""

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
import statsmodels.formula.api as smf
from lifelines import CoxPHFitter
from statsmodels.miscmodels.ordinal_model import OrderedModel

# Database connection; override with the WVS_DSN environment variable.
DSN = os.environ.get("WVS_DSN", "host=localhost dbname=mimiciv")  # libpq default user
OUT = Path(__file__).resolve().parent.parent / "results_v2"
HORIZON = 168.0  # 7 days, hours
PRIMARY_LANDMARK = 48
LANDMARKS = [24, 48, 72]
HGB_LABELS = ["<7", "7 to <8", "8 to <9", "9 to <10", ">=10"]
PROC_GROUPS = {
    "OPEN_AORTIC": "Open aortic",
    "EVAR": "EVAR",
    "ENDO_PERIPH_ANEURYSM": "EVAR",  # iliac/peripheral endovascular aneurysm repair, grouped with EVAR
    "OPEN_LE_BYPASS": "Open peripheral bypass",
    "CEA": "Carotid (CEA/CAS)",
    "CAS": "Carotid (CEA/CAS)",
    "PVI": "Peripheral endovascular",
}
COVARIATES = (
    "age + male + baseline_cr + C(proc_group, Treatment('Open aortic')) + nonelective"
    " + charlson + hx_chf + hx_ckd + icu_L + vaso_L + rbc_L + log_map65_L"
)
EXACT_T0 = ["1_pacu_arrival", "2_postop_icu_arrival", "3_unit_transfer_on_procedure_date",
            "4_postop_icu_arrival_next_day"]


# --------------------------------------------------------------------------
# Data access
# --------------------------------------------------------------------------
def read(con, sql):
    with con.cursor() as cur:
        cur.execute(sql)
        cols = [d.name for d in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=cols)


def load():
    with psycopg.connect(DSN) as con:
        d = {
            "cohort": read(con, """
                SELECT hadm_id, subject_id, index_category, dx_supported, nonelective, dx_ruptured_aneurysm,
                       t0_source, icu_timing_group, concomitant_cardiac_thoracic, dx_dissection, admission_seq,
                       age::float8 AS age, (gender='M')::int AS male,
                       baseline_cr::float8 AS baseline_cr, baseline_source, has_cr_dayof, has_cr_7d,
                       preop_hgb::float8 AS preop_hgb,
                       COALESCE(charlson,0) AS charlson, COALESCE(hx_chf,0) AS hx_chf,
                       COALESCE(hx_ckd,0) AS hx_ckd, COALESCE(hx_diabetes,0) AS hx_diabetes,
                       EXTRACT(EPOCH FROM (LEAST(dischtime, COALESCE(deathtime, dischtime)) - t0))/3600.0 AS end_hrs,
                       (deathtime IS NOT NULL AND deathtime <= t0 + INTERVAL '7 days')::int AS died_7d
                FROM wvs_v2.cohort"""),
            "kdigo": read(con, "SELECT hadm_id, hrs::float8 AS hrs, kdigo_stage, kdigo_stage_unanchored FROM wvs_v2.kdigo_series"),
            "hgb": read(con, "SELECT hadm_id, hrs::float8 AS hrs, hgb::float8 AS hgb FROM wvs_v2.hgb_series"),
            "rbc": read(con, "SELECT hadm_id, hrs::float8 AS hrs, itemid FROM wvs_v2.rbc_events"),
            "icu": read(con, "SELECT hadm_id, in_hrs::float8 AS in_hrs, out_hrs::float8 AS out_hrs FROM wvs_v2.icu_periods"),
            "ned": read(con, "SELECT hadm_id, start_hrs::float8 AS start_hrs, end_hrs::float8 AS end_hrs, ned::float8 AS ned FROM wvs_v2.ned_intervals"),
            "map": read(con, "SELECT hadm_id, start_hrs::float8 AS start_hrs, dur_hrs::float8 AS dur_hrs, map_value::float8 AS map_value FROM wvs_v2.map_intervals"),
            "derived": read(con, """
                SELECT hadm_id, MAX(aki_stage_creat) AS mit_cr_stage, MAX(aki_stage) AS mit_any_stage
                FROM wvs_v2.kdigo_derived_series GROUP BY hadm_id""").set_index("hadm_id"),
            "flow": read(con, "SELECT * FROM wvs_v2.cohort_flow ORDER BY step"),
        }
        # Red-cell product orders (hospital-wide), for the transfusion sensitivity analysis; optional.
        if read(con, "SELECT to_regclass('wvs_v2.rbc_orders') IS NOT NULL AS ok").ok[0]:
            d["rbc_orders"] = read(con, "SELECT hadm_id, hrs::float8 AS hrs FROM wvs_v2.rbc_orders")
    d["cohort"]["proc_group"] = d["cohort"]["index_category"].map(PROC_GROUPS)
    return d


# --------------------------------------------------------------------------
# Per-patient derivations
# --------------------------------------------------------------------------
def aki_summary(kdigo):
    k = kdigo[(kdigo.hrs > 0) & (kdigo.hrs <= HORIZON)]
    onset = k[k.kdigo_stage >= 1].groupby("hadm_id").hrs.min().rename("aki_onset_hrs")
    stage = k.groupby("hadm_id").kdigo_stage.max().rename("max_stage_7d")
    return pd.concat([onset, stage], axis=1)


def window_features(d, L):
    """Exposure and covariates measured in [0, L] hours; outcome in (L, 168]."""
    c = d["cohort"].set_index("hadm_id")
    hgb, k = d["hgb"], d["kdigo"]

    h = hgb[hgb.hrs <= L].groupby("hadm_id").hgb
    f = pd.DataFrame({"nadir_L": h.min(), "n_hgb_L": h.size()})

    post = k[(k.hrs > L) & (k.hrs <= HORIZON)]
    f["aki_after_L"] = post[post.kdigo_stage >= 1].groupby("hadm_id").size().gt(0)
    f["stage_after_L"] = post.groupby("hadm_id").kdigo_stage.max()
    f["n_cr_after_L"] = post.groupby("hadm_id").size()

    rbc = d["rbc"]
    f["rbc_L"] = rbc[rbc.hrs <= L].groupby("hadm_id").size().gt(0)

    icu = d["icu"]
    f["icu_L"] = icu[(icu.in_hrs < L) & (icu.out_hrs > 0)].groupby("hadm_id").size().gt(0)

    ned = d["ned"]
    ned_L = ned[ned.start_hrs < L]
    f["vaso_L"] = ned_L.groupby("hadm_id").size().gt(0)
    f["peak_ned_L"] = ned_L.groupby("hadm_id").ned.max()

    m = d["map"]
    m = m[(m.start_hrs < L) & (m.map_value < 65)].copy()
    m["dur"] = np.minimum(m.dur_hrs, L - m.start_hrs)
    f["map65_hrs_L"] = m.groupby("hadm_id").dur.sum()

    f = c.join(f, how="left")
    for col in ["aki_after_L", "rbc_L", "vaso_L", "icu_L"]:
        f[col] = f[col].eq(True).astype(int)
    for col in ["map65_hrs_L", "n_hgb_L", "n_cr_after_L"]:
        f[col] = f[col].fillna(0)
    f["stage_after_L"] = f["stage_after_L"].fillna(0).astype(int)
    f["log_map65_L"] = np.log1p(f["map65_hrs_L"])
    f["hgb_dec"] = -f["nadir_L"]
    f["hgb_cat"] = pd.cut(f["nadir_L"], [-np.inf, 7, 8, 9, 10, np.inf], right=False, labels=HGB_LABELS)
    return f


def landmark_cohort(d, aki, L):
    f = window_features(d, L).join(aki, how="left")
    flow = [("Analytic cohort (vascular surgery admissions with ICU care)", len(f))]
    f = f[~(f.aki_onset_hrs <= L)]
    flow.append((f"Excluded: AKI by {L} h (prevalent at landmark)", flow[-1][1] - len(f)))
    n = len(f)
    f = f[f.end_hrs > L]
    flow.append((f"Excluded: died or discharged before {L} h", n - len(f)))
    n = len(f)
    f = f[f.nadir_L.notna()]
    flow.append((f"Excluded: no hemoglobin measured 0-{L} h", n - len(f)))
    flow.append((f"{L}-h landmark analytic cohort", len(f)))
    flow.append((f"New KDIGO AKI {L} h to day 7", int(f.aki_after_L.sum())))
    return f.reset_index(), pd.DataFrame(flow, columns=["step", "n"])


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
def or_table(fit, terms, label):
    rows = []
    ci = fit.conf_int()
    for t in terms:
        if t not in fit.params:
            continue
        rows.append({
            "model": label, "term": t,
            "OR": np.exp(fit.params[t]), "CI_low": np.exp(ci.loc[t, 0]),
            "CI_high": np.exp(ci.loc[t, 1]), "p": fit.pvalues[t],
            "n": int(fit.nobs), "events": int(fit.model.endog.sum()),
        })
    return rows


def model_frame(df, formula):
    """Complete cases for the variables in the formula (needed for clustered SEs)."""
    used = [c for c in df.columns if re.search(rf"\b{re.escape(c)}\b", formula)]
    return df.dropna(subset=used)


def logit(df, exposure, label, covariates=COVARIATES):
    formula = f"aki_after_L ~ {exposure} + {covariates}"
    df = model_frame(df, formula)
    fit = smf.logit(formula, data=df).fit(
        disp=False, cov_type="cluster", cov_kwds={"groups": df["subject_id"].to_numpy()})
    terms = [t for t in fit.params.index if t.startswith(exposure.split("(")[0]) or "hgb_cat" in t]
    return fit, or_table(fit, terms, label)


def ordinal(df, label):
    df = df.copy()
    df["stage3"] = df.stage_after_L.clip(upper=2)  # 0, 1, 2-3
    df["stage3"] = pd.Categorical(df.stage3, categories=[0, 1, 2], ordered=True)
    fit = OrderedModel.from_formula(f"stage3 ~ hgb_dec + {COVARIATES}", data=df, distr="logit").fit(
        method="bfgs", disp=False, maxiter=2000,
        cov_type="cluster", cov_kwds={"groups": df["subject_id"].to_numpy()})
    ci = fit.conf_int()
    return [{"model": label, "term": "hgb_dec", "OR": np.exp(fit.params["hgb_dec"]),
             "CI_low": np.exp(ci.loc["hgb_dec", 0]), "CI_high": np.exp(ci.loc["hgb_dec", 1]),
             "p": fit.pvalues["hgb_dec"], "n": int(fit.nobs),
             "events": int((df.stage_after_L > 0).sum())}]


def time_varying_cox(d, aki, ids=None, return_long=False):
    """Running nadir hemoglobin (values drawn strictly before each risk interval).
    return_long=True returns the counting-process data instead of fitting the model."""
    c = d["cohort"].set_index("hadm_id").join(aki)
    if ids is not None:
        c = c[c.index.isin(ids)]
    hgb = d["hgb"].sort_values(["hadm_id", "hrs"])
    rbc = d["rbc"].groupby("hadm_id").hrs.apply(np.sort).to_dict()
    ned_start = d["ned"].groupby("hadm_id").start_hrs.min().to_dict()
    m = d["map"][d["map"].map_value < 65].sort_values(["hadm_id", "start_hrs"])
    m_by = {k: g for k, g in m.groupby("hadm_id")}
    hgb_by = {k: g for k, g in hgb.groupby("hadm_id")}
    icu_in = d["icu"].groupby("hadm_id").in_hrs.apply(np.sort).to_dict()

    rows, skipped_aki_before_exposure = [], 0
    for hid, r in c.iterrows():
        stop_all = min(HORIZON, r.end_hrs)
        event_time = r.aki_onset_hrs if pd.notna(r.aki_onset_hrs) and r.aki_onset_hrs <= stop_all else None
        end = event_time if event_time is not None else stop_all
        g = hgb_by.get(hid)
        times = list(g.hrs) if g is not None else []
        vals = list(g.hgb) if g is not None else []
        if pd.notna(r.preop_hgb):
            times, vals = [0.0] + times, [r.preop_hgb] + vals
        if not times:
            continue
        start0 = times[0]
        if end <= start0:
            if event_time is not None:
                skipped_aki_before_exposure += 1
            continue
        icu_t = icu_in.get(hid, np.array([]))
        cuts = sorted({t for t in list(times) + list(icu_t) if start0 <= t < end} | {start0})
        running = np.minimum.accumulate(vals)
        rbc_t = rbc.get(hid, np.array([]))
        mg = m_by.get(hid)
        for i, s in enumerate(cuts):
            e = cuts[i + 1] if i + 1 < len(cuts) else end
            if e <= s:
                continue
            nadir = running[np.searchsorted(times, s, side="right") - 1]
            map65 = 0.0
            if mg is not None:
                mm = mg[mg.start_hrs < s]
                map65 = float(np.minimum(mm.dur_hrs, s - mm.start_hrs).sum())
            rows.append({
                "id": hid, "subject_id": r.subject_id, "start": s, "stop": e,
                "event": int(event_time is not None and e == end),
                "hgb_dec": -nadir,
                "icu_so_far": int((icu_t <= s).any()),
                "rbc_so_far": int((rbc_t <= s).any()),
                "vaso_so_far": int(ned_start.get(hid, np.inf) <= s),
                "log_map65_so_far": np.log1p(map65),
                "age": r.age, "male": r.male, "baseline_cr": r.baseline_cr,
                "nonelective": r.nonelective, "charlson": r.charlson,
                "hx_chf": r.hx_chf, "hx_ckd": r.hx_ckd,
                **{f"pg_{k}": int(r.proc_group == v) for k, v in
                   [("evar", "EVAR"), ("bypass", "Open peripheral bypass"),
                    ("carotid", "Carotid (CEA/CAS)"), ("pvi", "Peripheral endovascular")]},
            })
    long = pd.DataFrame(rows)
    if return_long:
        return long, skipped_aki_before_exposure
    # Counting-process Cox model (delayed entry at each interval start) with
    # robust standard errors clustered by patient.
    cph = CoxPHFitter(penalizer=0.0)
    cph.fit(long.drop(columns="id"), duration_col="stop", event_col="event",
            entry_col="start", cluster_col="subject_id", robust=True)
    s = cph.summary
    out = s.loc[["hgb_dec", "icu_so_far", "rbc_so_far", "vaso_so_far", "log_map65_so_far"],
                ["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]]
    out.columns = ["HR", "CI_low", "CI_high", "p"]
    out.insert(0, "patients", long.id.nunique())
    out.insert(1, "events", int(long.event.sum()))
    return out.reset_index(names="term"), skipped_aki_before_exposure


# --------------------------------------------------------------------------
# Descriptive summaries
# --------------------------------------------------------------------------
def with_orders(d):
    """Copy of the data in which transfusion = ICU-charted red cells OR a red-cell product order."""
    d2 = dict(d)
    d2["rbc"] = pd.concat([d["rbc"][["hadm_id", "hrs"]], d["rbc_orders"][["hadm_id", "hrs"]]], ignore_index=True)
    return d2


def transfusion_orders(d, aki):
    """Validation of red-cell orders against ICU-charted transfusions, coverage, and the
    time-varying Cox model with order-based transfusion. Output: results_v2/22_transfusion_orders.csv"""
    o = d["rbc_orders"]
    o = o[(o.hrs > 0) & (o.hrs <= HORIZON)]
    r = d["rbc"]
    charted = r[(r.itemid == 225168) & (r.hrs > 0) & (r.hrs <= HORIZON)]     # ICU 'Packed Red Blood Cells'
    icu = d["icu"]
    o_by, r_by, icu_by = (dict(tuple(x.groupby("hadm_id"))) for x in (o, charted, icu))

    def in_icu(hid, t, tail=0.0):
        g = icu_by.get(hid)
        return g is not None and bool(((g.in_hrs <= t) & (g.out_hrs - tail >= t)).any())

    ppv_n = ppv_hit = sens_n = sens_hit = ward = 0
    for hid, g in o_by.items():
        rc = r_by.get(hid)
        for t in g.hrs:
            if not in_icu(hid, t):
                ward += 1
            if in_icu(hid, t, tail=12.0):
                ppv_n += 1
                ppv_hit += int(rc is not None and ((rc.hrs >= t) & (rc.hrs <= t + 12)).any())
    for hid, g in r_by.items():
        og = o_by.get(hid)
        for t in g.hrs:
            sens_n += 1
            sens_hit += int(og is not None and ((og.hrs >= t - 12) & (og.hrs <= t + 0.5)).any())
    icu_any = set(r[(r.hrs <= HORIZON)].hadm_id)
    both_any = icu_any | set(d["rbc_orders"][d["rbc_orders"].hrs <= HORIZON].hadm_id)
    cox_o, _ = time_varying_cox(with_orders(d), aki)
    h = cox_o.set_index("term").loc["hgb_dec"]
    rows = [
        ("Red-cell orders after time zero (7 d)", len(o), ""),
        ("Orders outside ICU time (ward)", ward, f"{100 * ward / len(o):.1f}%"),
        ("ICU orders followed by charted ICU red cells within 12 h", f"{ppv_hit}/{ppv_n}", f"{100 * ppv_hit / ppv_n:.1f}%"),
        ("Charted ICU red cells preceded by an order within 12 h", f"{sens_hit}/{sens_n}", f"{100 * sens_hit / sens_n:.1f}%"),
        ("Admissions transfused, ICU charting only", len(icu_any), ""),
        ("Admissions transfused, ICU charting or order", len(both_any), f"+{len(both_any) - len(icu_any)}"),
        ("Time-varying Cox HR (transfusion from orders and ICU charting)",
         f"{h.HR:.2f} ({h.CI_low:.2f}-{h.CI_high:.2f})", f"P={h.p:.4f}; {int(h.events)} events"),
    ]
    out = pd.DataFrame(rows, columns=["measure", "value", "detail"])
    out.to_csv(OUT / "22_transfusion_orders.csv", index=False)
    return out


def table1(df, by):
    rows = []
    def add(name, s, kind):
        for grp, g in [("Overall", df)] + [(f"{by}={k}", v) for k, v in df.groupby(by)]:
            col = g[s]
            if kind == "mean":
                val = f"{col.mean():.1f} ({col.std():.1f})"
            elif kind == "median":
                val = f"{col.median():.2f} [{col.quantile(.25):.2f}-{col.quantile(.75):.2f}]"
            else:
                val = f"{int(col.sum())} ({100*col.mean():.1f}%)"
            rows.append({"variable": name, "group": grp, "value": val, "n": len(g)})
    add("Age, y, mean (SD)", "age", "mean")
    add("Male sex", "male", "pct")
    add("Nonelective admission", "nonelective", "pct")
    add("Preoperative creatinine, mg/dL, median [IQR]", "baseline_cr", "median")
    add("Preoperative hemoglobin, g/dL, mean (SD)", "preop_hgb", "mean")
    add("Charlson index, mean (SD)", "charlson", "mean")
    add("Congestive heart failure", "hx_chf", "pct")
    add("Chronic kidney disease", "hx_ckd", "pct")
    add("Diabetes", "hx_diabetes", "pct")
    add("Nadir hemoglobin 0-48 h, g/dL, mean (SD)", "nadir_L", "mean")
    add("Red-cell transfusion (intraop through 48 h)", "rbc_L", "pct")
    add("Vasopressor 0-48 h", "vaso_L", "pct")
    add("In ICU at any time 0-48 h", "icu_L", "pct")
    add("Concomitant cardiac/thoracic surgery", "concomitant_cardiac_thoracic", "pct")
    add("Aortic dissection", "dx_dissection", "pct")
    add("Hours MAP <65 mmHg 0-48 h, median [IQR]", "map65_hrs_L", "median")
    t = pd.DataFrame(rows).pivot_table(index="variable", columns="group", values="value", aggfunc="first")
    n = pd.DataFrame(rows).groupby("group").n.first()
    t.columns = [f"{c} (n={n[c]})" for c in t.columns]
    return t


def fmt(df):
    df = df.copy()
    for c in ["OR", "HR", "CI_low", "CI_high"]:
        if c in df:
            df[c] = df[c].round(2)
    if "p" in df:
        df["p"] = df["p"].map(lambda p: "<.001" if p < .001 else f"{p:.4f}")  # full precision; rounded at reporting
    return df


# --------------------------------------------------------------------------
def main():
    OUT.mkdir(exist_ok=True)
    d = load()
    aki = aki_summary(d["kdigo"])
    c = d["cohort"].set_index("hadm_id").join(aki)
    c["aki_7d"] = c.aki_onset_hrs.notna().astype(int)

    # Cohort and outcome overview
    d["flow"].to_csv(OUT / "01_cohort_flow.csv", index=False)
    by_proc = c.groupby("proc_group").agg(
        n=("aki_7d", "size"), aki_7d=("aki_7d", "sum"),
        stage1=("max_stage_7d", lambda s: (s == 1).sum()),
        stage2=("max_stage_7d", lambda s: (s == 2).sum()),
        stage3=("max_stage_7d", lambda s: (s == 3).sum()))
    by_proc.loc["All"] = by_proc.sum()
    by_proc["aki_pct"] = (100 * by_proc.aki_7d / by_proc.n).round(1)
    by_proc.to_csv(OUT / "02_aki_by_procedure.csv")

    val = c.join(d["derived"], how="left")
    validation = pd.DataFrame([
        ("v2 cohort size (admissions)", len(c)),
        ("v2 unique patients", int(c.subject_id.nunique())),
        ("Time zero from PACU arrival (n)", int((c.t0_source == "1_pacu_arrival").sum())),
        ("Time zero from postoperative ICU arrival (n)", int(c.t0_source.isin(["2_postop_icu_arrival", "4_postop_icu_arrival_next_day"]).sum())),
        ("Time zero from unit transfer on procedure date (n)", int((c.t0_source == "3_unit_transfer_on_procedure_date").sum())),
        ("Time zero date only, noon on procedure date (n)", int((c.t0_source == "5_noon_on_procedure_date").sum())),
        ("v2 KDIGO creatinine AKI, 7 days (%)", round(100 * c.aki_7d.mean(), 1)),
        ("v2 sensitivity: 48-h rise not anchored to baseline, 7 days (%)",
         round(100 * c.index.isin(d["kdigo"].query("kdigo_stage_unanchored >= 1 and 0 < hrs <= @HORIZON").hadm_id).mean(), 1)),
        ("MIT-LCP derived KDIGO creatinine AKI, same patients, 7 days (%)",
         round(100 * (val.mit_cr_stage.fillna(0) > 0).mean(), 1)),
        ("MIT-LCP derived KDIGO creatinine + urine output AKI, 7 days (%)",
         round(100 * (val.mit_any_stage.fillna(0) > 0).mean(), 1)),
        ("Agreement v2 vs MIT-LCP creatinine AKI (%)",
         round(100 * (c.aki_7d == (val.mit_cr_stage.fillna(0) > 0).astype(int)).mean(), 1)),
        ("Baseline from creatinine <=24 h before surgery (n)", int((c.baseline_source == "1_within_24h_preop").sum())),
        ("Baseline from creatinine 24 h-90 d before surgery (n)", int((c.baseline_source == "2_24h_to_90d_preop").sum())),
        ("Baseline creatinine on the day of surgery (n)", int(c.has_cr_dayof.sum())),
        ("Baseline creatinine within 7 days of surgery (n)", int(c.has_cr_7d.sum())),
        ("Died within 7 days (n)", int(c.died_7d.sum())),
    ], columns=["measure", "value"])
    validation.to_csv(OUT / "03_aki_definition_validation.csv", index=False)

    # Primary landmark analysis + landmark sensitivity
    results, flows = [], []
    for L in LANDMARKS:
        lm, flow = landmark_cohort(d, aki, L)
        flow.insert(0, "landmark_h", L)
        flows.append(flow)
        tag = "PRIMARY" if L == PRIMARY_LANDMARK else "sensitivity"
        _, r = logit(lm, "hgb_dec", f"{tag}: landmark {L} h, continuous (per 1 g/dL lower)")
        results += r
        if L == PRIMARY_LANDMARK:
            primary = lm
            fit_cat, r = logit(lm, "C(hgb_cat, Treatment('>=10'))", f"{tag}: landmark {L} h, categorical")
            results += r
            results += ordinal(lm, f"{tag}: landmark {L} h, ordinal KDIGO stage (0 / 1 / 2-3)")
            _, r = logit(lm, "hgb_dec", "sensitivity: + preoperative hemoglobin",
                         COVARIATES + " + preop_hgb")
            results += r
            _, r = logit(lm, "hgb_dec", "sensitivity: without transfusion adjustment",
                         COVARIATES.replace(" + rbc_L", ""))
            results += r
            _, r = logit(lm, "hgb_dec", "sensitivity: + number of hemoglobin draws 0-48 h",
                         COVARIATES + " + n_hgb_L")
            results += r
            _, r = logit(lm[lm.nonelective == 0], "hgb_dec", "sensitivity: elective/same-day admissions only",
                         COVARIATES.replace(" + nonelective", ""))
            results += r
            _, r = logit(lm[lm.dx_ruptured_aneurysm == 0], "hgb_dec", "sensitivity: excluding ruptured aneurysm")
            results += r
            _, r = logit(lm[lm.dx_supported == 1], "hgb_dec",
                         "sensitivity: procedure confirmed by a supporting diagnosis code")
            results += r
            _, r = logit(lm[lm.concomitant_cardiac_thoracic == 0], "hgb_dec",
                         "sensitivity: excluding concomitant cardiac/thoracic surgery")
            results += r
            _, r = logit(lm[lm.dx_dissection == 0], "hgb_dec", "sensitivity: excluding aortic dissection")
            results += r
            _, r = logit(lm[lm.admission_seq == 1], "hgb_dec", "sensitivity: first admission per patient only")
            results += r
            _, r = logit(lm[lm.icu_timing_group == "1_postop_icu"], "hgb_dec",
                         "sensitivity: postoperative ICU admissions only",
                         COVARIATES.replace(" + icu_L", ""))
            results += r
            _, r = logit(lm[lm.t0_source.isin(EXACT_T0)], "hgb_dec",
                         "sensitivity: time zero from a timestamp (excludes date-only anchor)")
            results += r
            if "rbc_orders" in d:
                lm_o, _ = landmark_cohort(with_orders(d), aki, L)
                _, r = logit(lm_o, "hgb_dec", "sensitivity: transfusion from red cell orders and ICU charting")
                results += r
    pd.concat(flows).to_csv(OUT / "04_landmark_flow.csv", index=False)
    fmt(pd.DataFrame(results)).to_csv(OUT / "05_landmark_models.csv", index=False)

    cat = primary.groupby("hgb_cat", observed=False).agg(n=("aki_after_L", "size"), aki=("aki_after_L", "sum"))
    cat["aki_pct"] = (100 * cat.aki / cat.n).round(1)
    stage = pd.crosstab(primary.hgb_cat, primary.stage_after_L)
    stage.columns = [f"KDIGO stage {s}" for s in stage.columns]
    cat.join(stage).to_csv(OUT / "06_primary_incidence_by_hgb_category.csv")
    table1(primary, "aki_after_L").to_csv(OUT / "07_table1_primary_landmark.csv")

    # Time-varying Cox
    cox, skipped = time_varying_cox(d, aki)
    cox["note"] = f"{skipped} AKI cases occurred before any hemoglobin was available and were not at risk"
    fmt(cox).to_csv(OUT / "08_time_varying_cox.csv", index=False)
    if "rbc_orders" in d:
        transfusion_orders(d, aki)

    # Baseline-creatinine windows: same (most recent) value, different eligibility
    windows = [("Within 90 days (PRIMARY)", c.index),
               ("Within 7 days", c.index[c.has_cr_7d == 1]),
               ("Day of surgery", c.index[c.has_cr_dayof == 1])]
    lm24, _ = landmark_cohort(d, aki, 24)
    rows = []
    for name, ids in windows:
        sub = c.loc[ids]
        row = {"baseline_window": name, "admissions": len(sub),
               "aki_7d_pct": round(100 * sub.aki_7d.mean(), 1)}
        for L, lmdf in [(24, lm24), (48, primary)]:
            _, r = logit(lmdf[lmdf.hadm_id.isin(ids)], "hgb_dec", "")
            r = r[0]
            row[f"landmark_{L}h"] = f"{r['OR']:.2f} ({r['CI_low']:.2f}-{r['CI_high']:.2f}), P={r['p']:.3f}, {r['events']} events"
        cx, _ = time_varying_cox(d, aki, ids)
        h = cx.set_index("term").loc["hgb_dec"]
        row["time_varying_cox"] = f"{h.HR:.2f} ({h.CI_low:.2f}-{h.CI_high:.2f}), P={h.p:.3f}, {int(h.events)} events"
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "11_baseline_window_analyses.csv", index=False)

    # Console summary (aggregates only)
    pd.set_option("display.width", 200, "display.max_columns", 20, "display.max_colwidth", 80)
    for f in sorted(OUT.glob("*.csv")):
        print(f"\n=== {f.name}")
        print(pd.read_csv(f).to_string(index=False))


if __name__ == "__main__":
    main()
