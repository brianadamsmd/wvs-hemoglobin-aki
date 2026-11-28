/* ============================================================================
 WVS RESEARCH: VASCULAR SURGERY ADMISSIONS WITH ICU CARE, TIME-STAMPED
 HEMOGLOBIN AND KDIGO CREATININE AKI
 PostgreSQL / MIMIC-IV

 Reads only:   mimiciv_hosp, mimiciv_icu, mimiciv_derived
 Writes only:  wvs

 Run:
   psql -h localhost -d mimiciv -v ON_ERROR_STOP=1 \
        -f "SQL Scripts/WVS_temporal_pipeline.sql"

 Design
 ----------------------------------------------------------------------------
 COHORT (unit of analysis = admission; repeat admissions retained)
  1. Admissions with a qualifying vascular index procedure and an ICU stay at
     any time during the admission (before, after, or around the operation).
     icu_timing_group records which: postoperative ICU (procedure day or next
     day), ICU later in the stay, or ICU that began before surgery.
  2. Time zero (t0) = end of the index operation, not ICU arrival. MIMIC-IV
     has no operating-room times, so t0 is, in order of preference:
       PACU arrival on the procedure date; postoperative ICU arrival on the
       procedure date; first unit transfer on the procedure date;
       postoperative ICU arrival the next day; noon on the procedure date.
     t0_source records which; date-only anchors are tested in sensitivity.
  3. Procedure codes.
     - EVAR: 04V0[34]* and 04U0[34]*.
     - Non-aortic embolization (04V*, e.g., internal iliac, renal) does not
       count as peripheral intervention.
     - Procedure codes drive inclusion; ICD-10-PCS codes qualify on their own.
       Diagnoses are used only where the code cannot identify the vessel or
       intent: ICD-9 3950/3990 (localized by a lower-extremity arteriogram,
       88.48, or a PAD, aneurysm, graft-complication, or dissection
       diagnosis) and ICD-10 04V of iliac-to-popliteal arteries (peripheral
       aneurysm or dissection diagnosis).
     - Angioplasty by any approach (open = hybrid); renal/IMA angioplasty
       included with peripheral endovascular.
     - CEA: open approach only (percutaneous 03C* = stent-retriever stroke
       thrombectomy).
  4. Concomitant cardiac or thoracic aortic surgery is retained and flagged
     (concomitant_cardiac_thoracic). Exclusions: dialysis-access creation,
     ESRD or dialysis dependence, baseline creatinine >=4.0 mg/dL, and AKI
     already present before surgery (preop_aki_any, section 7), so every
     postoperative AKI is new AKI.

 BASELINE CREATININE
  Most recent creatinine in the 24 h before t0; if none, the most recent
  value within 90 days. See section 7.

 KDIGO (creatinine criteria + RRT), evaluated at every postoperative value
  Stage 1: Cr >=1.5 x baseline, OR rise >=0.3 mg/dL vs lowest value in the
           preceding 48 h that also exceeds baseline by >=0.3. Without the
           baseline anchor, creatinine recovering from a postoperative
           hemodilution dip can meet the 0.3 mg/dL rule; the unanchored rule
           is kept as a sensitivity column (kdigo_stage_unanchored).
  Stage 2: Cr >=2.0 x baseline.
  Stage 3: Cr >=3.0 x baseline, OR Cr >=4.0 with an acute rise (>=0.3 in 48 h
           or >=1.5 x baseline), OR initiation of RRT.
  Every value is time stamped (hours from t0), so onset time is exact.

 TEMPORAL GATING
  Hemoglobin, creatinine/KDIGO, transfusion, vasopressor, MAP and ICU-stay
  data are stored as time-stamped series relative to t0. MAP, vasopressor
  and transfusion data exist only while a patient is in the ICU; icu_periods
  lets the analysis account for that. The landmark and time-varying
  analyses are built in python script/analysis_temporal.py.
 ============================================================================ */

\timing on
DROP SCHEMA IF EXISTS wvs CASCADE;
CREATE SCHEMA wvs;
SET search_path TO wvs, public;

/* --------------------------------------------------------------------------
 1. ADMISSION-LEVEL DIAGNOSIS FLAGS
 -------------------------------------------------------------------------- */
CREATE TABLE dx_flags AS
SELECT hadm_id,
  MAX(((icd_version=9  AND (icd_code LIKE '4402%' OR icd_code LIKE '4403%' OR icd_code='4404'
                            OR icd_code LIKE '4442%' OR icd_code IN ('44381','44389','4439')))
    OR (icd_version=9  AND icd_code LIKE '2507%')                       -- diabetes with peripheral circulatory disorder
    OR (icd_version=10 AND (icd_code ~ '^I70[2-7]' OR icd_code LIKE 'I7092%' OR icd_code ~ '^I74[345]'
                            OR icd_code LIKE 'I739%'
                            OR icd_code ~ '^E(0[89]|1[013])5[12]')))::int) AS dx_pad,  -- diabetic peripheral angiopathy
  -- Peripheral graft/stent complications; used only with a lower-extremity arterial procedure code
  MAX(((icd_version=9  AND icd_code='99674')
    OR (icd_version=10 AND icd_code ~ '^T82(3|85[68]|86[78])'))::int) AS dx_graft_complication,
  MAX(((icd_version=9  AND icd_code IN ('4422','4423'))
    OR (icd_version=10 AND (icd_code LIKE 'I724%' OR icd_code LIKE 'I723%')))::int) AS dx_le_aneurysm,
  -- Carotid stenosis, or cerebral infarction due to carotid thrombosis/embolism/stenosis
  MAX(((icd_version=9  AND (icd_code LIKE '4331%' OR icd_code LIKE '4333%'))
    OR (icd_version=10 AND (icd_code LIKE 'I652%' OR icd_code ~ '^I63[012]3')))::int) AS dx_carotid,
  MAX(((icd_version=9  AND icd_code LIKE '4410%')
    OR (icd_version=10 AND icd_code LIKE 'I710%'))::int) AS dx_dissection,
  MAX(((icd_version=9  AND icd_code IN ('4413','4415','4416'))
    OR (icd_version=10 AND icd_code ~ '^I71([358]|3[0-9]|5[0-9])'))::int) AS dx_ruptured_aneurysm,
  MAX(((icd_version=9  AND (icd_code IN ('5856','V4511','V4512') OR icd_code LIKE 'V56%'))
    OR (icd_version=10 AND (icd_code IN ('N186','Z992') OR icd_code LIKE 'Z49%')))::int) AS dx_esrd_dialysis
FROM mimiciv_hosp.diagnoses_icd
GROUP BY hadm_id;
ALTER TABLE dx_flags ADD PRIMARY KEY (hadm_id);

/* --------------------------------------------------------------------------
 2. INDEX VASCULAR PROCEDURE
    Procedure codes drive inclusion. ICD-10-PCS codes name the vessel and the
    approach, so they qualify on their own. Diagnoses are used only where the
    procedure code cannot identify the vessel or intent:
      - ICD-9 3950/3990 ("other non-coronary vessel"): localized first by a
        same-admission lower-extremity arteriogram (ICD-9 88.48), otherwise by
        a PAD, peripheral aneurysm, graft-complication, or dissection
        diagnosis. ICD-9 3929 ("other peripheral bypass") qualifies alone.
      - Angioplasty/stenting (ICD-10 047, 037) qualifies by any approach,
        including open (hybrid operations). 047 includes renal and inferior
        mesenteric arteries (body parts 9, A, B).
      - ICD-10 04V of iliac-to-popliteal arteries ("restriction" = coil/plug/
        stent graft): the code is identical for aneurysm or dissection repair
        and for embolization of hemorrhage, so a peripheral aneurysm or
        dissection diagnosis is required.
    dx_supported records whether a confirming diagnosis was also coded (used
    for a sensitivity analysis, not for inclusion).
    Hierarchy when several qualify: OPEN_AORTIC > EVAR > ENDO_PERIPH_ANEURYSM
    > OPEN_LE_BYPASS > CEA > CAS > PVI. Index date = earliest date of the
    highest category.
 -------------------------------------------------------------------------- */
CREATE TABLE proc_flags AS
SELECT hadm_id,
  MAX((icd_version=9 AND icd_code='8848')::int) AS le_arteriogram,
  MAX(((icd_version=10 AND (icd_code ~ '^02[1R]' OR icd_code ~ '^02VW'))
    OR (icd_version=9  AND (icd_code LIKE '361%' OR icd_code LIKE '352%' OR icd_code IN ('3845','3973'))))::int) AS cardiac_thoracic,
  MAX(((icd_version=10 AND icd_code ~ '^031[3-9A-C]0.[DF]')
    OR (icd_version=9  AND icd_code IN ('3927','3942')))::int) AS dialysis_access
FROM mimiciv_hosp.procedures_icd GROUP BY hadm_id;
ALTER TABLE proc_flags ADD PRIMARY KEY (hadm_id);

CREATE TABLE proc_candidates AS
WITH x AS (
  SELECT p.subject_id, p.hadm_id, p.chartdate, p.seq_num, p.icd_code, p.icd_version,
    COALESCE(d.dx_pad,0) AS pad, COALESCE(d.dx_le_aneurysm,0) AS lea,
    COALESCE(d.dx_graft_complication,0) AS graft, COALESCE(d.dx_carotid,0) AS car,
    COALESCE(d.dx_dissection,0) AS dis, COALESCE(f.le_arteriogram,0) AS le_angio
  FROM mimiciv_hosp.procedures_icd p
  LEFT JOIN dx_flags d USING (hadm_id)
  LEFT JOIN proc_flags f USING (hadm_id)
)
SELECT subject_id, hadm_id, chartdate, seq_num, icd_code, icd_version, category,
  CASE category
    WHEN 'OPEN_AORTIC' THEN 1 WHEN 'EVAR' THEN 1 WHEN 'ENDO_PERIPH_ANEURYSM' THEN 1
    WHEN 'CEA' THEN car WHEN 'CAS' THEN car
    ELSE GREATEST(pad, lea, graft, dis) END AS dx_supported
FROM (
  SELECT x.*, CASE
    WHEN icd_version=9  AND icd_code IN ('3844','3925') THEN 'OPEN_AORTIC'
    WHEN icd_version=10 AND (icd_code ~ '^04[RU]00' OR icd_code ~ '^04B00' OR icd_code ~ '^041[0CD]0') THEN 'OPEN_AORTIC'
    WHEN icd_version=9  AND icd_code='3971' THEN 'EVAR'
    WHEN icd_version=10 AND icd_code ~ '^04[UV]0[34]' THEN 'EVAR'
    WHEN icd_version=9  AND icd_code='3979' AND (lea=1 OR dis=1) THEN 'ENDO_PERIPH_ANEURYSM'
    WHEN icd_version=10 AND icd_code ~ '^04V[CDEFHJKLMN][34]' AND (lea=1 OR dis=1) THEN 'ENDO_PERIPH_ANEURYSM'
    WHEN icd_version=9  AND icd_code='3929' THEN 'OPEN_LE_BYPASS'
    WHEN icd_version=10 AND icd_code ~ '^041[EFHJKLMNPQRSTUVW]0' THEN 'OPEN_LE_BYPASS'
    WHEN icd_version=9  AND icd_code='3812' THEN 'CEA'
    WHEN icd_version=10 AND icd_code ~ '^03C[HJKLMN]0ZZ' THEN 'CEA'
    WHEN icd_version=9  AND icd_code IN ('0061','0063') THEN 'CAS'
    WHEN icd_version=10 AND icd_code ~ '^037[HJKL][034]' THEN 'CAS'
    WHEN icd_version=9  AND icd_code IN ('3950','3990') AND (le_angio=1 OR pad=1 OR graft=1 OR dis=1) THEN 'PVI'
    WHEN icd_version=10 AND icd_code ~ '^047[9ABCDEFHJKLMNPQRSTUVWY][034]' THEN 'PVI'
    WHEN icd_version=10 AND icd_code ~ '^04C[CDEFHJKLMNPQRSTUVWY][34]' THEN 'PVI'
  END AS category
  FROM x
) y
WHERE category IS NOT NULL;

CREATE TABLE index_procedure AS
WITH ranked AS (
  SELECT *, CASE category WHEN 'OPEN_AORTIC' THEN 1 WHEN 'EVAR' THEN 2 WHEN 'ENDO_PERIPH_ANEURYSM' THEN 3
                          WHEN 'OPEN_LE_BYPASS' THEN 4 WHEN 'CEA' THEN 5 WHEN 'CAS' THEN 6 WHEN 'PVI' THEN 7 END AS cat_rank
  FROM proc_candidates
), best AS (
  -- Ties (same category and date) go to the code listed first on the admission (seq_num), so the
  -- recorded index code is the same on every run.
  SELECT DISTINCT ON (hadm_id) subject_id, hadm_id, category, cat_rank, chartdate, icd_code, icd_version, dx_supported
  FROM ranked ORDER BY hadm_id, cat_rank, chartdate, seq_num, icd_code
)
SELECT b.subject_id, b.hadm_id, b.category AS index_category, b.chartdate AS index_date,
       b.icd_code AS index_icd_code, b.icd_version AS index_icd_version, b.dx_supported,
       (SELECT STRING_AGG(DISTINCT r.category, ',') FROM ranked r WHERE r.hadm_id=b.hadm_id) AS all_categories
FROM best b;
ALTER TABLE index_procedure ADD PRIMARY KEY (hadm_id);

/* --------------------------------------------------------------------------
 3. ICU STAYS RELATIVE TO THE OPERATION
 -------------------------------------------------------------------------- */
CREATE TABLE icu_timing AS
SELECT ip.hadm_id,
  COUNT(*) AS n_icu_stays,
  BOOL_OR(i.intime::date < ip.index_date) AS any_preop_icu,
  (ARRAY_AGG(i.stay_id ORDER BY i.intime) FILTER (
     WHERE i.intime::date BETWEEN ip.index_date AND ip.index_date + 1))[1] AS postop_stay_id,
  (ARRAY_AGG(i.intime ORDER BY i.intime) FILTER (
     WHERE i.intime::date BETWEEN ip.index_date AND ip.index_date + 1))[1] AS postop_icu_intime
FROM index_procedure ip
JOIN mimiciv_icu.icustays i USING (hadm_id)
GROUP BY ip.hadm_id;
ALTER TABLE icu_timing ADD PRIMARY KEY (hadm_id);

/* --------------------------------------------------------------------------
 4. TIME ZERO = END OF THE INDEX OPERATION
 -------------------------------------------------------------------------- */
CREATE TABLE op_anchor AS
WITH a AS (
  SELECT ip.hadm_id, ip.index_date, t.postop_icu_intime,
    (SELECT MIN(tr.intime) FROM mimiciv_hosp.transfers tr
      WHERE tr.hadm_id=ip.hadm_id AND tr.careunit='PACU' AND tr.intime::date=ip.index_date) AS pacu_in,
    (SELECT MIN(tr.intime) FROM mimiciv_hosp.transfers tr
      WHERE tr.hadm_id=ip.hadm_id AND tr.eventtype='transfer' AND tr.intime::date=ip.index_date) AS transfer_in
  FROM index_procedure ip JOIN icu_timing t USING (hadm_id)
)
SELECT hadm_id,
  COALESCE(pacu_in,
           CASE WHEN postop_icu_intime::date=index_date THEN postop_icu_intime END,
           transfer_in,
           postop_icu_intime,
           index_date::timestamp + INTERVAL '12 hours') AS t0,
  CASE WHEN pacu_in IS NOT NULL THEN '1_pacu_arrival'
       WHEN postop_icu_intime::date=index_date THEN '2_postop_icu_arrival'
       WHEN transfer_in IS NOT NULL THEN '3_unit_transfer_on_procedure_date'
       WHEN postop_icu_intime IS NOT NULL THEN '4_postop_icu_arrival_next_day'
       ELSE '5_noon_on_procedure_date' END AS t0_source
FROM a;
ALTER TABLE op_anchor ADD PRIMARY KEY (hadm_id);

/* --------------------------------------------------------------------------
 5. CANDIDATE COHORT (one row per admission with an ICU stay)
 -------------------------------------------------------------------------- */
CREATE TABLE cohort_candidates AS
SELECT ip.*, a.admittime, a.dischtime, a.deathtime, a.admission_type, a.hospital_expire_flag,
       p.gender, p.anchor_age + (EXTRACT(YEAR FROM a.admittime) - p.anchor_year) AS age,
       t.n_icu_stays, t.any_preop_icu, t.postop_stay_id,
       CASE WHEN t.postop_stay_id IS NOT NULL AND NOT t.any_preop_icu THEN '1_postop_icu'
            WHEN t.postop_stay_id IS NOT NULL THEN '2_preop_and_postop_icu'
            WHEN t.any_preop_icu THEN '3_preop_icu_only'
            ELSE '4_icu_later_in_stay' END AS icu_timing_group,
       o.t0, o.t0_source,
       COALESCE(d.dx_esrd_dialysis,0) AS dx_esrd_dialysis,
       COALESCE(d.dx_ruptured_aneurysm,0) AS dx_ruptured_aneurysm,
       COALESCE(d.dx_dissection,0) AS dx_dissection,
       COALESCE(f.cardiac_thoracic,0) AS concomitant_cardiac_thoracic,
       COALESCE(f.dialysis_access,0) AS dialysis_access
FROM index_procedure ip
JOIN icu_timing t ON t.hadm_id = ip.hadm_id
JOIN op_anchor o ON o.hadm_id = ip.hadm_id
JOIN mimiciv_hosp.admissions a ON a.hadm_id = ip.hadm_id
JOIN mimiciv_hosp.patients p ON p.subject_id = ip.subject_id
LEFT JOIN dx_flags d ON d.hadm_id = ip.hadm_id
LEFT JOIN proc_flags f ON f.hadm_id = ip.hadm_id;
ALTER TABLE cohort_candidates ADD PRIMARY KEY (hadm_id);

/* --------------------------------------------------------------------------
 6. LAB EXTRACT (single pass over labevents for candidate patients)
    50912 creatinine, 51222 hemoglobin (CBC), 50813 lactate
 -------------------------------------------------------------------------- */
CREATE TABLE labs_raw AS
SELECT le.subject_id, le.hadm_id, le.charttime, le.itemid, le.valuenum::numeric AS valuenum
FROM mimiciv_hosp.labevents le
JOIN (SELECT subject_id, MIN(t0) - INTERVAL '90 days' AS lo, MAX(t0) + INTERVAL '8 days' AS hi
      FROM cohort_candidates GROUP BY subject_id) w USING (subject_id)
WHERE le.itemid IN (50912, 51222, 50813)
  AND le.valuenum IS NOT NULL
  AND le.charttime BETWEEN w.lo AND w.hi;
CREATE INDEX labs_raw_idx ON labs_raw (subject_id, itemid, charttime);
ANALYZE labs_raw;

/* --------------------------------------------------------------------------
 7. PREOPERATIVE BASELINE CREATININE AND HEMOGLOBIN
    Baseline hierarchy (relative to t0, the end of surgery):
      1. most recent creatinine in the 24 h before t0
      2. otherwise the most recent creatinine 24 h to 90 days before t0
    Creatinine drawn between PACU and ICU arrival is postoperative and falls
    after t0, so it is never used as the baseline.
    Baseline-window analyses use the same (most recent) value and differ only
    in who has one: has_cr_dayof (calendar day of surgery, before t0),
    has_cr_7d (within 7 days), all patients (within 90 days, primary).
    preop_aki_any = AKI present before surgery, any of:
      - the 24-h value is >=1.5x or >=0.3 above the most recent outpatient
        value (8-90 days)  [preop_aki_flag]
      - any in-hospital creatinine between admission and t0 that is >=1.5x
        the lowest value in the prior 7 days or >=0.3 above the lowest in the
        prior 48 h  [preop_inhosp_aki]
      - renal replacement therapy started before t0
 -------------------------------------------------------------------------- */
CREATE TABLE baseline AS
SELECT c.hadm_id,
  cr24.cr AS cr_preop_24h, cr90.cr AS cr_preop_24h_90d, outpt.cr AS cr_outpatient_8_90d,
  COALESCE(cr24.cr, cr90.cr) AS baseline_cr,
  CASE WHEN cr24.cr IS NOT NULL THEN '1_within_24h_preop'
       WHEN cr90.cr IS NOT NULL THEN '2_24h_to_90d_preop' END AS baseline_source,
  EXISTS (SELECT 1 FROM labs_raw l WHERE l.subject_id=c.subject_id AND l.itemid=50912
          AND l.charttime < c.t0 AND l.charttime::date = c.index_date)::int AS has_cr_dayof,
  EXISTS (SELECT 1 FROM labs_raw l WHERE l.subject_id=c.subject_id AND l.itemid=50912
          AND l.charttime < c.t0 AND l.charttime >= c.t0 - INTERVAL '7 days')::int AS has_cr_7d,
  (cr24.cr IS NOT NULL AND outpt.cr IS NOT NULL
    AND (cr24.cr >= 1.5*outpt.cr OR cr24.cr >= outpt.cr + 0.3))::int AS preop_aki_flag,
  EXISTS (
    SELECT 1 FROM labs_raw l WHERE l.subject_id=c.subject_id AND l.itemid=50912
      AND l.charttime >= c.admittime AND l.charttime < c.t0
      AND (l.valuenum >= 1.5*(SELECT MIN(l2.valuenum) FROM labs_raw l2 WHERE l2.subject_id=c.subject_id AND l2.itemid=50912
                               AND l2.charttime >= l.charttime - INTERVAL '7 days' AND l2.charttime < l.charttime)
        OR l.valuenum - (SELECT MIN(l2.valuenum) FROM labs_raw l2 WHERE l2.subject_id=c.subject_id AND l2.itemid=50912
                          AND l2.charttime >= l.charttime - INTERVAL '48 hours' AND l2.charttime < l.charttime) >= 0.3)
  )::int AS preop_inhosp_aki,
  EXISTS (SELECT 1 FROM mimiciv_icu.procedureevents pe WHERE pe.hadm_id=c.hadm_id
          AND pe.itemid IN (225802,225803,225809,225441,225805) AND pe.starttime < c.t0)::int AS preop_rrt,
  hgb.hgb AS preop_hgb
FROM cohort_candidates c
LEFT JOIN LATERAL (
  SELECT l.valuenum AS cr FROM labs_raw l
  WHERE l.subject_id=c.subject_id AND l.itemid=50912
    AND l.charttime >= c.t0 - INTERVAL '24 hours' AND l.charttime < c.t0
  ORDER BY l.charttime DESC LIMIT 1) cr24 ON TRUE
LEFT JOIN LATERAL (
  SELECT l.valuenum AS cr FROM labs_raw l
  WHERE l.subject_id=c.subject_id AND l.itemid=50912
    AND l.charttime >= c.t0 - INTERVAL '90 days' AND l.charttime < c.t0 - INTERVAL '24 hours'
  ORDER BY l.charttime DESC LIMIT 1) cr90 ON TRUE
LEFT JOIN LATERAL (
  SELECT l.valuenum AS cr FROM labs_raw l
  WHERE l.subject_id=c.subject_id AND l.itemid=50912
    AND l.charttime >= c.t0 - INTERVAL '90 days' AND l.charttime < c.t0 - INTERVAL '7 days'
  ORDER BY l.charttime DESC LIMIT 1) outpt ON TRUE
LEFT JOIN LATERAL (
  SELECT l.valuenum AS hgb FROM labs_raw l
  WHERE l.subject_id=c.subject_id AND l.itemid=51222 AND l.valuenum BETWEEN 3 AND 20
    AND l.charttime >= c.t0 - INTERVAL '7 days' AND l.charttime < c.t0
  ORDER BY l.charttime DESC LIMIT 1) hgb ON TRUE;
ALTER TABLE baseline ADD PRIMARY KEY (hadm_id);
ALTER TABLE baseline ADD COLUMN preop_aki_any int;
UPDATE baseline SET preop_aki_any = GREATEST(preop_aki_flag, preop_inhosp_aki, preop_rrt);

/* --------------------------------------------------------------------------
 8. FINAL COHORT + FLOW
 -------------------------------------------------------------------------- */
CREATE TABLE cohort AS
SELECT c.*, b.baseline_cr, b.baseline_source, b.has_cr_dayof, b.has_cr_7d, b.preop_hgb,
  ROW_NUMBER() OVER (PARTITION BY c.subject_id ORDER BY c.t0) AS admission_seq,
  ch.charlson_comorbidity_index AS charlson,
  ch.congestive_heart_failure AS hx_chf,
  GREATEST(ch.diabetes_without_cc, ch.diabetes_with_cc) AS hx_diabetes,
  ch.renal_disease AS hx_ckd,
  ch.chronic_pulmonary_disease AS hx_copd,
  (c.admission_type IN ('EW EMER.','DIRECT EMER.','URGENT'))::int AS nonelective
FROM cohort_candidates c
JOIN baseline b USING (hadm_id)
LEFT JOIN mimiciv_derived.charlson ch USING (hadm_id)
WHERE c.dialysis_access = 0
  AND c.dx_esrd_dialysis = 0
  AND b.baseline_cr IS NOT NULL
  AND b.baseline_cr < 4.0
  AND b.preop_aki_any = 0
  AND c.age >= 18;
ALTER TABLE cohort ADD PRIMARY KEY (hadm_id);

CREATE TABLE cohort_flow AS
SELECT 1 AS step, 'Admissions with a qualifying vascular index procedure and an ICU stay'::text AS description, COUNT(*) AS n FROM cohort_candidates
UNION ALL SELECT 2, 'Excluded: dialysis-access procedure', COUNT(*) FROM cohort_candidates WHERE dialysis_access=1
UNION ALL SELECT 3, 'Excluded: ESRD or dialysis dependence', COUNT(*) FROM cohort_candidates WHERE dialysis_access=0 AND dx_esrd_dialysis=1
UNION ALL SELECT 4, 'Excluded: no preoperative creatinine within 90 days of surgery', COUNT(*) FROM cohort_candidates c JOIN baseline b USING (hadm_id) WHERE dialysis_access=0 AND dx_esrd_dialysis=0 AND b.baseline_cr IS NULL
UNION ALL SELECT 5, 'Excluded: preoperative creatinine >=4.0 mg/dL', COUNT(*) FROM cohort_candidates c JOIN baseline b USING (hadm_id) WHERE dialysis_access=0 AND dx_esrd_dialysis=0 AND b.baseline_cr >= 4.0
UNION ALL SELECT 5.5, 'Excluded: AKI present before surgery', COUNT(*) FROM cohort_candidates c JOIN baseline b USING (hadm_id) WHERE dialysis_access=0 AND dx_esrd_dialysis=0 AND b.baseline_cr < 4.0 AND b.preop_aki_any=1
UNION ALL SELECT 6, 'Analytic cohort (admissions)', COUNT(*) FROM cohort
UNION ALL SELECT 7, 'Unique patients', COUNT(DISTINCT subject_id) FROM cohort
UNION ALL SELECT 8, '  ICU: postoperative only', COUNT(*) FROM cohort WHERE icu_timing_group='1_postop_icu'
UNION ALL SELECT 9, '  ICU: before and after surgery', COUNT(*) FROM cohort WHERE icu_timing_group='2_preop_and_postop_icu'
UNION ALL SELECT 10, '  ICU: before surgery only', COUNT(*) FROM cohort WHERE icu_timing_group='3_preop_icu_only'
UNION ALL SELECT 11, '  ICU: later in the stay (>1 day after surgery)', COUNT(*) FROM cohort WHERE icu_timing_group='4_icu_later_in_stay'
UNION ALL SELECT 12, '  Concomitant cardiac or thoracic aortic surgery', SUM(concomitant_cardiac_thoracic) FROM cohort
UNION ALL SELECT 13, '  Aortic dissection diagnosis', SUM(dx_dissection) FROM cohort
UNION ALL SELECT 14, '  Repeat admissions of the same patient', COUNT(*) FILTER (WHERE admission_seq > 1) FROM cohort
UNION ALL SELECT 15, '  Baseline creatinine on the day of surgery', SUM(has_cr_dayof) FROM cohort
UNION ALL SELECT 16, '  Baseline creatinine within 7 days of surgery', SUM(has_cr_7d) FROM cohort;

/* --------------------------------------------------------------------------
 9. TIME-STAMPED SERIES (hours from t0 = end of the index operation)
 -------------------------------------------------------------------------- */
-- 9a. ICU periods (any ICU stay of the admission) relative to t0
CREATE TABLE icu_periods AS
SELECT c.hadm_id, i.stay_id,
  EXTRACT(EPOCH FROM (i.intime - c.t0))/3600.0 AS in_hrs,
  EXTRACT(EPOCH FROM (i.outtime - c.t0))/3600.0 AS out_hrs
FROM cohort c JOIN mimiciv_icu.icustays i ON i.hadm_id=c.hadm_id;

-- 9b. Creatinine from 48 h before t0 (for the 48-h rise rule) to 7 days after
CREATE TABLE creat_series AS
SELECT c.hadm_id, l.charttime, l.valuenum AS cr,
       EXTRACT(EPOCH FROM (l.charttime - c.t0))/3600.0 AS hrs
FROM cohort c JOIN labs_raw l ON l.subject_id=c.subject_id AND l.itemid=50912
WHERE l.charttime >  c.t0 - INTERVAL '48 hours'
  AND l.charttime <= c.t0 + INTERVAL '7 days'
  AND l.valuenum > 0;
CREATE INDEX creat_series_idx ON creat_series (hadm_id, charttime);

-- 9c. RRT initiation after t0
CREATE TABLE rrt_events AS
SELECT c.hadm_id, MIN(EXTRACT(EPOCH FROM (pe.starttime - c.t0))/3600.0) AS rrt_start_hrs
FROM cohort c JOIN mimiciv_icu.procedureevents pe ON pe.hadm_id=c.hadm_id
WHERE pe.itemid IN (225802,225803,225809,225441,225805)
  AND pe.starttime > c.t0 AND pe.starttime <= c.t0 + INTERVAL '7 days'
GROUP BY c.hadm_id;

-- 9d. KDIGO creatinine stage at every postoperative creatinine (+ RRT rows)
CREATE TABLE kdigo_series AS
WITH s AS (
  SELECT cs.hadm_id, cs.charttime, cs.hrs, cs.cr, c.baseline_cr,
    (SELECT MIN(p.cr) FROM creat_series p
      WHERE p.hadm_id=cs.hadm_id AND p.charttime >= cs.charttime - INTERVAL '48 hours'
        AND p.charttime < cs.charttime) AS low_48h
  FROM creat_series cs JOIN cohort c USING (hadm_id)
  WHERE cs.hrs > 0
)
SELECT hadm_id, hrs, cr, baseline_cr, low_48h,
  ROUND(cr / baseline_cr, 3) AS ratio_to_baseline,
  -- Primary: the 0.3 mg/dL / 48-h rise must also exceed the preoperative
  -- baseline by 0.3, so recovery from postoperative hemodilution is not AKI.
  CASE
    WHEN cr >= 3.0*baseline_cr
      OR (cr >= 4.0 AND cr >= baseline_cr + 0.3
          AND (cr - COALESCE(low_48h, cr) >= 0.3 OR cr >= 1.5*baseline_cr)) THEN 3
    WHEN cr >= 2.0*baseline_cr THEN 2
    WHEN cr >= 1.5*baseline_cr
      OR (cr - COALESCE(low_48h, cr) >= 0.3 AND cr >= baseline_cr + 0.3) THEN 1
    ELSE 0
  END AS kdigo_stage,
  -- Sensitivity: rise vs 48-h low only (MIT-LCP style), not anchored to baseline
  CASE
    WHEN cr >= 3.0*baseline_cr
      OR (cr >= 4.0 AND (cr - COALESCE(low_48h, cr) >= 0.3 OR cr >= 1.5*baseline_cr)) THEN 3
    WHEN cr >= 2.0*baseline_cr THEN 2
    WHEN cr >= 1.5*baseline_cr OR cr - COALESCE(low_48h, cr) >= 0.3 THEN 1
    ELSE 0
  END AS kdigo_stage_unanchored,
  'creatinine'::text AS source
FROM s
UNION ALL
SELECT hadm_id, rrt_start_hrs, NULL, NULL, NULL, NULL, 3, 3, 'rrt' FROM rrt_events;
CREATE INDEX kdigo_series_idx ON kdigo_series (hadm_id, hrs);

-- 9e. Hemoglobin after t0 (CBC hemoglobin, plausible range)
CREATE TABLE hgb_series AS
SELECT c.hadm_id, EXTRACT(EPOCH FROM (l.charttime - c.t0))/3600.0 AS hrs, l.valuenum AS hgb
FROM cohort c JOIN labs_raw l ON l.subject_id=c.subject_id AND l.itemid=51222
WHERE l.charttime >= c.t0 AND l.charttime <= c.t0 + INTERVAL '7 days'
  AND l.valuenum BETWEEN 3 AND 20;
CREATE INDEX hgb_series_idx ON hgb_series (hadm_id, hrs);

-- 9f. Lactate after t0
CREATE TABLE lactate_series AS
SELECT c.hadm_id, EXTRACT(EPOCH FROM (l.charttime - c.t0))/3600.0 AS hrs, l.valuenum AS lactate
FROM cohort c JOIN labs_raw l ON l.subject_id=c.subject_id AND l.itemid=50813
WHERE l.charttime >= c.t0 AND l.charttime <= c.t0 + INTERVAL '7 days';

-- 9g. Red-cell transfusion events recorded in the ICU data (including OR/PACU
--     units charted on ICU arrival); ward transfusions are not captured
CREATE TABLE rbc_events AS
SELECT c.hadm_id, EXTRACT(EPOCH FROM (i.starttime - c.t0))/3600.0 AS hrs, i.itemid, i.amount
FROM cohort c JOIN mimiciv_icu.inputevents i ON i.hadm_id=c.hadm_id
WHERE i.itemid IN (225168, 226368, 227070)
  AND i.amount > 0
  AND i.starttime >= c.index_date::timestamp
  AND i.starttime <= c.t0 + INTERVAL '7 days';

-- 9g2. Red-cell product orders from provider order entry (hospital-wide, so ward
--      transfusions are included); used in a sensitivity analysis. Same window as 9g.
--      Orders are not administrations and carry no unit count; validated against
--      ICU-charted transfusions in analysis_temporal.transfusion_orders().
CREATE TABLE rbc_orders AS
SELECT c.hadm_id, EXTRACT(EPOCH FROM (p.ordertime - c.t0))/3600.0 AS hrs
FROM cohort c JOIN mimiciv_hosp.poe p ON p.hadm_id=c.hadm_id
WHERE p.order_subtype = 'Red Cell Product Order'
  AND p.transaction_type = 'New'
  AND p.ordertime >= c.index_date::timestamp
  AND p.ordertime <= c.t0 + INTERVAL '7 days';

-- 9h. Norepinephrine-equivalent dose intervals (any ICU stay), clipped to [t0, t0+7d]
CREATE TABLE ned_intervals AS
SELECT c.hadm_id,
  EXTRACT(EPOCH FROM (GREATEST(n.starttime, c.t0) - c.t0))/3600.0 AS start_hrs,
  EXTRACT(EPOCH FROM (LEAST(n.endtime, c.t0 + INTERVAL '7 days') - c.t0))/3600.0 AS end_hrs,
  n.norepinephrine_equivalent_dose AS ned
FROM cohort c
JOIN mimiciv_icu.icustays i ON i.hadm_id=c.hadm_id
JOIN mimiciv_derived.norepinephrine_equivalent_dose n ON n.stay_id=i.stay_id
WHERE n.starttime < c.t0 + INTERVAL '7 days' AND n.endtime > c.t0
  AND n.norepinephrine_equivalent_dose > 0;

-- 9i. MAP intervals (40-180 mmHg, simultaneous values averaged,
--     gaps >=4 h not carried), any ICU stay, up to 7 days after t0
CREATE TABLE map_intervals AS
WITH x AS (
  SELECT c.hadm_id, ce.charttime, AVG(ce.valuenum)::numeric AS map_value,
         EXTRACT(EPOCH FROM (ce.charttime - c.t0))/3600.0 AS hrs
  FROM cohort c JOIN mimiciv_icu.chartevents ce ON ce.hadm_id=c.hadm_id
  WHERE ce.itemid IN (220052, 220181, 225312)
    AND ce.charttime >= c.t0 AND ce.charttime <= c.t0 + INTERVAL '7 days'
    AND ce.valuenum BETWEEN 40 AND 180
  GROUP BY c.hadm_id, ce.charttime, c.t0
), o AS (
  SELECT *, LEAD(hrs) OVER (PARTITION BY hadm_id ORDER BY hrs) AS next_hrs FROM x
)
SELECT hadm_id, hrs AS start_hrs, next_hrs - hrs AS dur_hrs, map_value
FROM o WHERE next_hrs IS NOT NULL AND next_hrs - hrs > 0 AND next_hrs - hrs < 4;

-- 9j. Official MIT-LCP KDIGO stages for validation (creatinine and urine output)
CREATE TABLE kdigo_derived_series AS
SELECT c.hadm_id, EXTRACT(EPOCH FROM (k.charttime - c.t0))/3600.0 AS hrs,
       k.aki_stage_creat, k.aki_stage_uo, k.aki_stage
FROM cohort c
JOIN mimiciv_icu.icustays i ON i.hadm_id=c.hadm_id
JOIN mimiciv_derived.kdigo_stages k ON k.stay_id=i.stay_id
WHERE k.charttime > c.t0 AND k.charttime <= c.t0 + INTERVAL '7 days';

/* --------------------------------------------------------------------------
 10. AUDIT
 -------------------------------------------------------------------------- */
SELECT * FROM cohort_flow ORDER BY step;
SELECT index_category, COUNT(*) AS n FROM cohort GROUP BY 1 ORDER BY 2 DESC;
SELECT t0_source, COUNT(*) AS n FROM cohort GROUP BY 1 ORDER BY 1;
SELECT baseline_source, COUNT(*) AS n FROM cohort GROUP BY 1 ORDER BY 1;
