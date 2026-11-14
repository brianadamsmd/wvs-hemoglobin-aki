/* ============================================================================
 WVS MASTER PIPELINE (SQL) - recreates every database object used in the
 manuscript "Low postoperative hemoglobin is not associated with subsequent
 acute kidney injury after major vascular surgery" from the MIMIC-IV v3.1 and MIMIC-IV-ECHO v1.0.1 source tables.

 Run from the "WVS Research" folder:
   psql -h localhost -d mimiciv -v ON_ERROR_STOP=1 \
        -f "SQL Scripts/00_WVS_master_pipeline.sql"
 or, to run SQL + all analyses + tables + figures in one step:
   ~/.venvs/wvs_v2/bin/python "python script/run_master_pipeline.py"

 Steps
   1. Load MIMIC-IV-ECHO tabular files into schema mimiciv_echo (only if the
      schema is not already present; ~5 min).        load_mimic_iv_echo.sql
   2. Build the cohort, baseline creatinine, KDIGO series and time-stamped
      exposure series in schema wvs_v2.              WVS_v2_temporal_pipeline.sql
   3. Cardiac phenotype (coronary disease; reduced EF, echo first) and
      calendar period, used for Table I and the 10 g/dL subgroup.
 ============================================================================ */

\set ON_ERROR_STOP on

-- 1. MIMIC-IV-ECHO (skipped when already loaded)
SELECT (to_regclass('mimiciv_echo.lvef') IS NULL) AS need_echo \gset
\if :need_echo
  \echo 'Loading MIMIC-IV-ECHO tabular files...'
  \ir load_mimic_iv_echo.sql
\else
  \echo 'mimiciv_echo.lvef present; skipping echo load.'
\endif

-- 2. Cohort and time-stamped series
\ir WVS_v2_temporal_pipeline.sql

-- 3. Cardiac phenotype and calendar period
SET search_path TO wvs_v2, public;
DROP TABLE IF EXISTS cardiac_flags;
CREATE TABLE cardiac_flags AS
WITH dx AS (
  SELECT c.hadm_id,
    BOOL_OR((d.icd_version=10 AND d.icd_code ~ '^I2[0-5]') OR (d.icd_version=9 AND d.icd_code ~ '^41[0-4]')) AS chd,
    BOOL_OR((d.icd_version=10 AND d.icd_code ~ '^I50[24]') OR (d.icd_version=9 AND d.icd_code ~ '^428[24]')) AS hfref_icd
  FROM cohort c LEFT JOIN mimiciv_hosp.diagnoses_icd d USING (hadm_id)
  GROUP BY c.hadm_id
), ef AS (
  -- most recent echo LVEF within 1 year before the end of surgery
  SELECT DISTINCT ON (c.hadm_id) c.hadm_id, l.lvef_point
  FROM cohort c JOIN mimiciv_echo.lvef l ON l.subject_id = c.subject_id
  WHERE l.lvef_point IS NOT NULL AND l.measurement_datetime < c.t0
    AND l.measurement_datetime >= c.t0 - INTERVAL '1 year'
  ORDER BY c.hadm_id, l.measurement_datetime DESC
)
SELECT dx.hadm_id,
  COALESCE(dx.chd, false)::int AS chd,
  COALESCE(dx.hfref_icd, false)::int AS hfref_icd,
  ef.lvef_point AS preop_lvef_1y,
  (CASE WHEN ef.lvef_point IS NOT NULL THEN ef.lvef_point < 40
        ELSE COALESCE(dx.hfref_icd, false) END)::int AS low_ef,
  p.anchor_year_group
FROM dx
LEFT JOIN ef USING (hadm_id)
JOIN cohort c USING (hadm_id)
JOIN mimiciv_hosp.patients p ON p.subject_id = c.subject_id;
ALTER TABLE cardiac_flags ADD PRIMARY KEY (hadm_id);

SELECT COUNT(*) AS admissions, SUM(chd) AS coronary_disease, SUM(low_ef) AS low_ef,
       COUNT(preop_lvef_1y) AS echo_within_1y
FROM cardiac_flags;

/* --------------------------------------------------------------------------
   Reliability of ICU urine output for KDIGO staging (descriptive; used in the
   coauthor justification document, not in the manuscript)
   -------------------------------------------------------------------------- */
\ir WVS_uo_reliability.sql
\ir WVS_uo_validity.sql
