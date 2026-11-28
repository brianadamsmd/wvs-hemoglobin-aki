"""
WVS MASTER PIPELINE - recreates every number, table and figure in the
manuscript from the local MIMIC-IV v3.1 / MIMIC-IV-ECHO database.

Run from the "WVS Research" folder:
    ~/.venvs/wvs_v2/bin/python "python script/run_master_pipeline.py"            # SQL + analyses
    ~/.venvs/wvs_v2/bin/python "python script/run_master_pipeline.py" --skip-sql # analyses only

Steps
  1. SQL Scripts/00_WVS_master_pipeline.sql  (cohort, KDIGO, time-stamped series, echo)
  2. analysis_v2_temporal.py      -> results_v2/01-11 (main, landmark, Cox, sensitivity)
  3. analysis_v2_anemia_burden.py -> results_v2/12-14 (exploratory anemia burden, specified after the
                                     primary results; 7 g/dL primary, cardiac subgroup = coronary
                                     disease or reduced EF)
  3b. analysis_v2_severity.py     -> results_v2/19 (exploratory: KDIGO stage 2-3, stage 3, RRT,
                                     progression from stage 1)
  3c. analysis_v2_procedure_interaction.py -> results_v2/20 (exploratory: hemoglobin x index
                                     operation interaction in the time-varying Cox model)
  3e. analysis_v2_open_endovascular.py -> results_v2/23 (exploratory: open vs endovascular repair,
                                     separate models by approach)
  3f. analysis_v2_reporting.py   -> results_v2/24 (STROBE/RECORD reporting items: unadjusted
                                     estimates, follow-up, missing data, calendar period and
                                     ICD revision)
  4. Table I, forest plot data, figures (TIFF, 300 dpi)
  5. results_v2/manuscript_numbers.json - every number quoted in the manuscript

Only aggregate results are written; no patient-level rows leave the database.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import psycopg
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis_v2_anemia_burden as burden  # noqa: E402
import analysis_v2_severity as severity  # noqa: E402
import analysis_v2_procedure_interaction as proc_int  # noqa: E402
import analysis_v2_open_endovascular as open_endo  # noqa: E402
import analysis_v2_reporting as reporting  # noqa: E402
import analysis_v2_temporal as temporal  # noqa: E402

ROOT = HERE.parent
OUT = temporal.OUT
FIG = OUT / "figures"
DSN = temporal.DSN
MASTER_SQL = ROOT / "SQL Scripts" / "00_WVS_master_pipeline.sql"


def read(sql):
    with psycopg.connect(DSN) as con:
        return temporal.read(con, sql)


def run_sql():
    print(f"Running {MASTER_SQL.name} ...", flush=True)
    subprocess.run(["psql", "-h", "localhost", "-d", "mimiciv", "-v", "ON_ERROR_STOP=1",
                    "-q", "-f", str(MASTER_SQL)], cwd=MASTER_SQL.parent, check=True)


# --------------------------------------------------------------------------
# Table I: characteristics of the analytic cohort by 7-day AKI
# --------------------------------------------------------------------------
def table1(c):
    def pct(s):
        return f"{int(s.sum())} ({100 * s.mean():.1f})"

    def mean_sd(s):
        return f"{s.mean():.1f} ± {s.std():.1f}"

    def med_iqr(s, d=2):
        return f"{s.median():.{d}f} ({s.quantile(.25):.{d}f}-{s.quantile(.75):.{d}f})"

    def p_cat(col):
        tab = pd.crosstab(c[col], c.aki_7d)
        return stats.chi2_contingency(tab)[1] if tab.shape[0] > 1 else np.nan

    def p_cont(col, kind):
        a, b = c.loc[c.aki_7d == 1, col].dropna(), c.loc[c.aki_7d == 0, col].dropna()
        return (stats.ttest_ind(a, b, equal_var=False).pvalue if kind == "mean"
                else stats.mannwhitneyu(a, b).pvalue)

    for r in ["Asian", "Black", "Hispanic or Latino", "White", "Other or unknown"]:
        c[f"race_{r}"] = (c.race_group == r).astype(int)
    for g in ["Open aortic", "EVAR", "Open peripheral bypass", "Carotid (CEA/CAS)", "Peripheral endovascular"]:
        c[f"pg_{g}"] = (c.proc_group == g).astype(int)
    for g in ["1_postop_icu", "2_preop_and_postop_icu", "3_preop_icu_only", "4_icu_later_in_stay"]:
        c[f"icu_{g}"] = (c.icu_timing_group == g).astype(int)
    groups = [("All", c), ("No AKI", c[c.aki_7d == 0]), ("AKI", c[c.aki_7d == 1])]
    rows = []

    def add(label, fn, col, p=None, missing=False):
        row = {"Characteristic": label}
        for g, df in groups:
            row[f"{g} (n = {len(df)})"] = fn(df[col])
        row["P value"] = "" if p is None else ("<.001" if p < .001 else f"{p:.3f}".lstrip("0"))
        if missing:
            row["Characteristic"] += f" [missing, {int(c[col].isna().sum())}]"
        rows.append(row)

    def header(label):
        rows.append({"Characteristic": label})

    header("Demographics")
    add("Age, years, mean ± SD", mean_sd, "age", p_cont("age", "mean"))
    add("Male sex, No. (%)", pct, "male", p_cat("male"))
    header("Race and ethnicity (administrative)")   # alphabetical (JVS), other or unknown last
    for r in ["Asian", "Black", "Hispanic or Latino", "White", "Other or unknown"]:
        add(f"  {r}", pct, f"race_{r}")
    rows[-5]["P value"] = (lambda p: "<.001" if p < .001 else f"{p:.3f}".lstrip("0"))(p_cat("race_group"))
    add("Nonelective admission", pct, "nonelective", p_cat("nonelective"))
    header("Index procedure")
    for g in ["Open aortic", "EVAR", "Open peripheral bypass", "Carotid (CEA/CAS)", "Peripheral endovascular"]:
        add(f"  {g}", pct, f"pg_{g}")
    rows[-5]["P value"] = (lambda p: "<.001" if p < .001 else f"{p:.3f}".lstrip("0"))(p_cat("proc_group"))
    add("Concomitant cardiac or thoracic aortic surgery", pct, "concomitant_cardiac_thoracic", p_cat("concomitant_cardiac_thoracic"))
    add("Ruptured aortic aneurysm", pct, "dx_ruptured_aneurysm", p_cat("dx_ruptured_aneurysm"))
    add("Aortic dissection", pct, "dx_dissection", p_cat("dx_dissection"))
    header("Comorbidity")
    add("Charlson comorbidity index, median (IQR)", lambda s: med_iqr(s, 0), "charlson", p_cont("charlson", "median"))
    add("Coronary artery disease", pct, "chd", p_cat("chd"))
    add("Congestive heart failure", pct, "hx_chf", p_cat("hx_chf"))
    add("Reduced ejection fraction", pct, "low_ef", p_cat("low_ef"))
    add("Chronic kidney disease", pct, "hx_ckd", p_cat("hx_ckd"))
    add("Diabetes mellitus", pct, "hx_diabetes", p_cat("hx_diabetes"))
    header("Preoperative laboratory values")
    add("Creatinine, mg/dL, median (IQR)", med_iqr, "baseline_cr", p_cont("baseline_cr", "median"))
    add("Hemoglobin, g/dL, mean ± SD", mean_sd, "preop_hgb", p_cont("preop_hgb", "mean"), missing=True)
    header("ICU care relative to the operation")
    for g, lab in [("1_postop_icu", "Postoperative only"), ("2_preop_and_postop_icu", "Before and after surgery"),
                   ("3_preop_icu_only", "Before surgery only"), ("4_icu_later_in_stay", "Later in the stay")]:
        add(f"  {lab}", pct, f"icu_{g}")
    rows[-4]["P value"] = (lambda p: "<.001" if p < .001 else f"{p:.3f}".lstrip("0"))(p_cat("icu_timing_group"))
    t = pd.DataFrame(rows).fillna("")
    t.to_csv(OUT / "15_table1_cohort_by_aki.csv", index=False)
    return t


# --------------------------------------------------------------------------
# Figures (black and white, TIFF 300 dpi)
# --------------------------------------------------------------------------
def fig_flow(flow, lm_flow):
    f = flow.set_index("step").n
    boxes = [
        (f"Admissions with a qualifying vascular index\nprocedure and an ICU stay (MIMIC-IV v3.1)\nn = {int(f[1]):,}", None),
        (None, "Excluded\n"
               f"  Dialysis-access procedure: {int(f[2])}\n"
               f"  ESRD or dialysis dependence: {int(f[3])}\n"
               f"  No preoperative creatinine within 90 days: {int(f[4])}\n"
               f"  Preoperative creatinine ≥4.0 mg/dL: {int(f[5])}\n"
               f"  AKI present before surgery: {int(f[5.5])}"),
        (f"Analytic cohort\n{int(f[6]):,} admissions ({int(f[7]):,} patients)", None),
    ]
    lm = lm_flow[lm_flow.landmark_h == 48].set_index("step").n
    lm_steps = list(lm.index)
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    ax.axis("off")
    kw = dict(ha="center", va="center", fontsize=10, family="serif",
              bbox=dict(boxstyle="square,pad=0.6", fc="white", ec="black"))
    ax.text(0.35, 0.92, boxes[0][0], **kw)
    ax.text(0.62, 0.72, boxes[1][1], ha="left", va="center", fontsize=10, family="serif",
            bbox=dict(boxstyle="square,pad=0.6", fc="white", ec="black"))
    ax.text(0.35, 0.52, boxes[2][0], **kw)
    ax.text(0.35, 0.22, f"48-hour landmark cohort\nn = {int(lm[lm_steps[-2]]):,}\n"
                        f"(new AKI 48 hours to day 7: {int(lm[lm_steps[-1]])})", **kw)
    ax.text(0.62, 0.36, "Excluded at the landmark\n"
                        f"  AKI by 48 hours: {int(lm[lm_steps[1]])}\n"
                        f"  Died or discharged before 48 hours: {int(lm[lm_steps[2]])}\n"
                        f"  No hemoglobin 0-48 hours: {int(lm[lm_steps[3]])}",
            ha="left", va="center", fontsize=10, family="serif",
            bbox=dict(boxstyle="square,pad=0.6", fc="white", ec="black"))
    for y0, y1 in [(0.86, 0.58), (0.46, 0.29)]:
        ax.annotate("", xy=(0.35, y1), xytext=(0.35, y0), arrowprops=dict(arrowstyle="->", lw=1))
    for y in (0.72, 0.36):
        ax.annotate("", xy=(0.61, y), xytext=(0.35, y), arrowprops=dict(arrowstyle="->", lw=1))
    fig.savefig(FIG / "Figure1_cohort_flow.tif", dpi=300, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def fig_forest(est):
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(est) + 1.2))
    y = np.arange(len(est))[::-1]
    for yi, (_, r) in zip(y, est.iterrows()):
        ax.plot([r.lo, r.hi], [yi, yi], color="black", linewidth=1)
        ax.plot(r.est, yi, marker="s" if r.bold else "o", color="black", markersize=6 if r.bold else 4)
    ax.axvline(1, color="black", linestyle="--", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(est.label, family="serif", fontsize=10)
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticks([0.7, 0.85, 1, 1.2, 1.4])
    ax.set_xticklabels(["0.7", "0.85", "1.0", "1.2", "1.4"], family="serif")
    ax.set_xlabel("Odds ratio or hazard ratio per 1 g/dL lower hemoglobin (95% CI)", family="serif")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(FIG / "Figure2_forest.tif", dpi=300, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-sql", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    if not a.skip_sql:
        run_sql()

    print("Running main temporal analyses ...", flush=True)
    temporal.main()
    print("Running exploratory anemia-burden analyses ...", flush=True)
    d = temporal.load()
    aki = temporal.aki_summary(d["kdigo"])
    flags = burden.cardiac_flags()
    burden.describe(d, aki, flags)
    burden.models(d, aki, flags, primary=7, cardiac_def="either")
    print("Running exploratory severe-AKI analyses ...", flush=True)
    sev = severity.main()
    print("Running exploratory procedure-group interaction ...", flush=True)
    pint = proc_int.main()
    print("Running exploratory open vs endovascular stratification ...", flush=True)
    oe = open_endo.main()
    print("Running reporting items (unadjusted, follow-up, missing data, period) ...", flush=True)
    rep_items = reporting.main()

    # Cohort-level data for Table I (aggregated before writing)
    extra = read("""
        SELECT c.hadm_id,
          CASE WHEN a.race ILIKE 'WHITE%' THEN 'White' WHEN a.race ILIKE 'BLACK%' THEN 'Black'
               WHEN a.race ILIKE 'HISPANIC%' OR a.race ILIKE 'SOUTH AMERICAN' THEN 'Hispanic or Latino'
               WHEN a.race ILIKE 'ASIAN%' THEN 'Asian' ELSE 'Other or unknown' END AS race_group,
          CASE WHEN a.race = 'OTHER' THEN 'other'
               WHEN a.race IN ('UNKNOWN', 'UNABLE TO OBTAIN', 'PATIENT DECLINED TO ANSWER') THEN 'unknown'
               ELSE 'specific' END AS race_other_kind,
          f.chd, f.low_ef, f.hfref_icd, f.preop_lvef_1y::float8 AS preop_lvef_1y, f.anchor_year_group
        FROM wvs_v2.cohort c JOIN mimiciv_hosp.admissions a USING (hadm_id)
        JOIN wvs_v2.cardiac_flags f USING (hadm_id)""").set_index("hadm_id")
    c = d["cohort"].set_index("hadm_id").join(aki).join(extra)
    c["aki_7d"] = c.aki_onset_hrs.notna().astype(int)
    t1 = table1(c.copy())

    # Collected results
    flow = pd.read_csv(OUT / "01_cohort_flow.csv")
    lm_flow = pd.read_csv(OUT / "04_landmark_flow.csv")
    lm = pd.read_csv(OUT / "05_landmark_models.csv")
    cox = pd.read_csv(OUT / "08_time_varying_cox.csv")
    windows = pd.read_csv(OUT / "11_baseline_window_analyses.csv")
    bz = pd.read_csv(OUT / "13_anemia_burden_cox.csv")
    bl = pd.read_csv(OUT / "14_anemia_burden_landmark.csv")
    dist = pd.read_csv(OUT / "12_anemia_exposure_distributions.csv")
    by_proc = pd.read_csv(OUT / "02_aki_by_procedure.csv").set_index("proc_group")

    # Figures
    fig_flow(flow, lm_flow)

    def row(df, model, term="hgb_dec"):
        r = df[(df.model == model) & (df.term == term)].iloc[0]
        return r

    forest = []
    for L, tag in [(24, "sensitivity"), (48, "PRIMARY"), (72, "sensitivity")]:
        r = row(lm, f"{tag}: landmark {L} h, continuous (per 1 g/dL lower)")
        forest.append((f"Landmark {L} h", r.OR, r.CI_low, r.CI_high, L == 48))
    h = cox.set_index("term").loc["hgb_dec"]
    forest.append(("Time-varying Cox (running nadir)", h.HR, h.CI_low, h.CI_high, True))
    for m, lab in [("sensitivity: + preoperative hemoglobin", "48 h + preoperative hemoglobin"),
                   ("sensitivity: elective/same-day admissions only", "48 h, elective admissions"),
                   ("sensitivity: postoperative ICU admissions only", "48 h, postoperative ICU only"),
                   ("sensitivity: excluding concomitant cardiac/thoracic surgery", "48 h, no cardiac/thoracic surgery"),
                   ("sensitivity: first admission per patient only", "48 h, first admission per patient"),
                   ("sensitivity: time zero from a timestamp (excludes date-only anchor)", "48 h, timestamped time zero")]:
        r = row(lm, m)
        forest.append((lab, r.OR, r.CI_low, r.CI_high, False))
    fe = pd.DataFrame(forest, columns=["label", "est", "lo", "hi", "bold"])
    fig_forest(fe)
    fe.to_csv(OUT / "18_forest_plot_data.csv", index=False)

    # manuscript_numbers.json
    fl = flow.set_index("step").n
    val = pd.read_csv(OUT / "03_aki_definition_validation.csv").set_index("measure").value
    cohort_n = int(fl[6])
    num = {
        "mimic_version": "MIMIC-IV v3.1; MIMIC-IV-ECHO v1.0.1",
        "flow": {k: int(v) for k, v in fl.items()},
        "flow_labels": flow.set_index("step").description.to_dict(),
        "cohort_admissions": cohort_n, "cohort_patients": int(fl[7]),
        "anchor_year_groups": c.anchor_year_group.value_counts().sort_index().to_dict(),
        "procedures": c.index_category.value_counts().to_dict(),
        "proc_groups": by_proc[["n", "aki_7d", "aki_pct", "stage1", "stage2", "stage3"]].to_dict(orient="index"),
        "age_mean": round(c.age.mean(), 1), "age_sd": round(c.age.std(), 1),
        "male_n": int(c.male.sum()), "male_pct": round(100 * c.male.mean(), 1),
        "nonelective_n": int(c.nonelective.sum()), "nonelective_pct": round(100 * c.nonelective.mean(), 1),
        "aki_7d_n": int(c.aki_7d.sum()), "aki_7d_pct": round(100 * c.aki_7d.mean(), 1),
        "aki_unanchored_pct": float(val["v2 sensitivity: 48-h rise not anchored to baseline, 7 days (%)"]),
        "mit_cr_pct": float(val["MIT-LCP derived KDIGO creatinine AKI, same patients, 7 days (%)"]),
        "mit_agreement_pct": float(val["Agreement v2 vs MIT-LCP creatinine AKI (%)"]),
        "t0_sources": c.t0_source.value_counts().sort_index().to_dict(),
        "baseline_sources": c.baseline_source.value_counts().to_dict(),
        "has_cr_dayof": int(c.has_cr_dayof.sum()), "has_cr_7d": int(c.has_cr_7d.sum()),
        "preop_hgb_missing": int(c.preop_hgb.isna().sum()),
        "icu_timing": c.icu_timing_group.value_counts().sort_index().to_dict(),
        "concomitant_cardiac": int(c.concomitant_cardiac_thoracic.sum()),
        "dissection": int(c.dx_dissection.sum()), "ruptured": int(c.dx_ruptured_aneurysm.sum()),
        "repeat_admissions": int((c.admission_seq > 1).sum()),
        "dx_supported": int(c.dx_supported.sum()),
        "chd": int(c.chd.sum()), "low_ef": int(c.low_ef.sum()),
        "chd_or_low_ef": int(((c.chd == 1) | (c.low_ef == 1)).sum()),
        "chd_and_low_ef": int(((c.chd == 1) & (c.low_ef == 1)).sum()),
        "echo_1y": int(c.preop_lvef_1y.notna().sum()),
        "followup": {"ended_before_7d_no_aki": int((c.aki_7d.eq(0) & (c.end_hrs < temporal.HORIZON)).sum()),
                     "died_before_7d_no_aki": int((c.aki_7d.eq(0) & (c.end_hrs < temporal.HORIZON) & c.died_7d.eq(1)).sum())},
        "race_other_detail": c[c.race_group == "Other or unknown"].race_other_kind.value_counts().to_dict(),
        "echo_low_ef": int((c.preop_lvef_1y < 40).sum()),
        "echo_low_ef_coded": int(((c.preop_lvef_1y < 40) & (c.hfref_icd == 1)).sum()),
        "median_onset_hrs": float(c.aki_onset_hrs.median()),
        "onset_iqr": [float(c.aki_onset_hrs.quantile(.25)), float(c.aki_onset_hrs.quantile(.75))],
        "landmark_flow": lm_flow.to_dict(orient="records"),
        "landmark_models": lm.to_dict(orient="records"),
        "cox": cox.drop(columns="note").to_dict(orient="records"),
        "cox_note": cox.note.iloc[0],
        "baseline_windows": windows.to_dict(orient="records"),
        "burden_cox": bz.drop(columns="note").to_dict(orient="records"),
        "burden_note": bz.note.iloc[0],
        "burden_landmark": bl.to_dict(orient="records"),
        "burden_distribution": dist.to_dict(orient="records"),
        "died_7d": int(c.died_7d.sum()),
        "severity": sev.to_dict(orient="records"),
        "procedure_interaction": pint.to_dict(orient="records"),
        "transfusion_orders": pd.read_csv(OUT / "22_transfusion_orders.csv").fillna("").to_dict(orient="records"),
        "open_endovascular": oe.fillna("").to_dict(orient="records"),
        "reporting_items": rep_items.fillna("").to_dict(orient="records"),
    }
    num["onset_within_24h"] = int((c.aki_onset_hrs <= 24).sum())
    cat = read("""
        SELECT COUNT(*) FILTER (WHERE index_category='OPEN_LE_BYPASS' AND index_icd_version=9 AND index_icd_code='3929') AS bypass_icd9_3929,
               COUNT(*) FILTER (WHERE index_category='PVI' AND index_icd_version=10 AND index_icd_code ~ '^047[9AB]') AS visceral_angioplasty,
               COUNT(*) FILTER (WHERE index_category IN ('PVI','CAS') AND index_icd_version=10
                                AND index_icd_code ~ '^0[34]7' AND substr(index_icd_code,5,1)='0') AS open_approach_angioplasty,
               COUNT(*) FILTER (WHERE index_category='ENDO_PERIPH_ANEURYSM') AS endo_periph_aneurysm
        FROM wvs_v2.cohort""").iloc[0]
    num["category_detail"] = {k: int(v) for k, v in cat.items()}
    (OUT / "manuscript_numbers.json").write_text(json.dumps(num, indent=1, default=str))
    print("\nTable I preview:\n", t1.head(8).to_string(index=False))
    print(f"\nWrote {OUT / 'manuscript_numbers.json'} and figures in {FIG}")


if __name__ == "__main__":
    main()
