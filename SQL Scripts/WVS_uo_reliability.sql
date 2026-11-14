/* ==========================================================================
   WVS - Reliability of ICU urine output (UO) for KDIGO staging in the cohort
   Descriptive only (no outcome models). Aggregate output only.

   Window: time zero (end of surgery) to 7 days, ICU time only (UO is charted
   only in the ICU). Sources: mimiciv_icu.outputevents (urine item IDs) and the
   MIT-LCP derived concepts urine_output, weight_durations, kdigo_uo, kdigo_stages
   (UO stage requires >= 6 h of observation in the window, per MIT-LCP).

   Run after the cohort pipeline:
     psql -d mimiciv -f "SQL Scripts/WVS_uo_reliability.sql"
   ========================================================================== */
SET search_path TO wvs_v2, public;

-- ICU time inside (0, 168] h per stay
DROP TABLE IF EXISTS uo_icu_win;
CREATE TABLE uo_icu_win AS
SELECT c.hadm_id, c.subject_id, c.t0, c.icu_timing_group, ip.stay_id,
       GREATEST(ip.in_hrs, 0) AS w_in, LEAST(ip.out_hrs, 168) AS w_out
FROM cohort c JOIN icu_periods ip ON ip.hadm_id = c.hadm_id
WHERE ip.out_hrs > 0 AND ip.in_hrs < 168;

-- Raw urine entries by source inside each stay's window
DROP TABLE IF EXISTS uo_entries;
CREATE TABLE uo_entries AS
SELECT w.hadm_id, w.stay_id, EXTRACT(EPOCH FROM (o.charttime - w.t0))/3600.0 AS hrs, o.itemid, o.value,
       CASE o.itemid WHEN 226559 THEN 'Foley' WHEN 226560 THEN 'Void' WHEN 226561 THEN 'Condom catheter'
            WHEN 226567 THEN 'Straight catheter' WHEN 227488 THEN 'GU irrigant in' WHEN 227489 THEN 'GU irrigant out'
            ELSE 'Other (suprapubic, nephrostomy, stent, ileal conduit)' END AS source
FROM uo_icu_win w
JOIN mimiciv_icu.outputevents o ON o.stay_id = w.stay_id
WHERE o.itemid IN (226559,226560,226561,226584,226563,226564,226565,226567,226557,226558,227488,227489)
  AND o.charttime >  w.t0 + w.w_in  * INTERVAL '1 hour'
  AND o.charttime <= w.t0 + w.w_out * INTERVAL '1 hour';

-- Per-stay charting gaps (derived urine_output, i.e. net of irrigant)
DROP TABLE IF EXISTS uo_gaps;
CREATE TABLE uo_gaps AS
WITH u AS (
  SELECT w.hadm_id, w.stay_id, w.w_in, w.w_out,
         EXTRACT(EPOCH FROM (u.charttime - w.t0))/3600.0 AS hrs
  FROM uo_icu_win w JOIN mimiciv_derived.urine_output u ON u.stay_id = w.stay_id
  WHERE u.charttime > w.t0 + w.w_in * INTERVAL '1 hour' AND u.charttime <= w.t0 + w.w_out * INTERVAL '1 hour'),
g AS (
  SELECT hadm_id, stay_id, w_in, w_out, hrs,
         hrs - COALESCE(LAG(hrs) OVER (PARTITION BY stay_id ORDER BY hrs), w_in) AS gap
  FROM u)
SELECT w.hadm_id, w.stay_id, w.w_out - w.w_in AS icu_hrs, COUNT(g.hrs) AS n_entries,
       MAX(GREATEST(g.gap, 0)) AS max_gap_internal,
       w.w_out - COALESCE(MAX(g.hrs), w.w_in) AS tail_gap
FROM uo_icu_win w LEFT JOIN g ON g.stay_id = w.stay_id
GROUP BY w.hadm_id, w.stay_id, w.w_in, w.w_out;

-- Weight available during the stay
DROP TABLE IF EXISTS uo_weight;
CREATE TABLE uo_weight AS
SELECT w.stay_id,
       BOOL_OR(wd.weight IS NOT NULL) AS has_weight,
       BOOL_OR(wd.weight_type = 'admit') AS has_admit_weight,
       MIN(wd.weight) AS min_wt, MAX(wd.weight) AS max_wt
FROM uo_icu_win w LEFT JOIN mimiciv_derived.weight_durations wd ON wd.stay_id = w.stay_id
GROUP BY w.stay_id;

-- UO-based and creatinine-based AKI per admission (7 days)
DROP TABLE IF EXISTS uo_vs_cr;
CREATE TABLE uo_vs_cr AS
WITH uo AS (
  SELECT hadm_id, MAX(aki_stage_uo) AS max_uo_stage,
         MIN(hrs) FILTER (WHERE aki_stage_uo >= 1) AS uo_onset,
         COUNT(*) FILTER (WHERE aki_stage_uo IS NOT NULL) AS n_uo_evaluable
  FROM kdigo_derived_series GROUP BY hadm_id),
cr AS (
  SELECT hadm_id, MAX(kdigo_stage) AS max_cr_stage, MIN(hrs) FILTER (WHERE kdigo_stage >= 1) AS cr_onset
  FROM kdigo_series WHERE hrs > 0 AND hrs <= 168 GROUP BY hadm_id),
icu AS (SELECT hadm_id, SUM(w_out - w_in) AS icu_hrs, MIN(w_in) AS first_icu_hrs FROM uo_icu_win GROUP BY hadm_id),
src AS (
  SELECT hadm_id, BOOL_OR(source = 'Foley') AS any_foley,
         BOOL_OR(source IN ('Void','Condom catheter','Straight catheter')) AS any_noncath
  FROM uo_entries GROUP BY hadm_id)
SELECT c.hadm_id, c.icu_timing_group, icu.icu_hrs, icu.first_icu_hrs,
       COALESCE(uo.max_uo_stage, 0) AS uo_stage, uo.uo_onset, COALESCE(uo.n_uo_evaluable, 0) AS n_uo_evaluable,
       COALESCE(cr.max_cr_stage, 0) AS cr_stage, cr.cr_onset,
       COALESCE(src.any_foley, false) AS any_foley, COALESCE(src.any_noncath, false) AS any_noncath
FROM cohort c
LEFT JOIN uo ON uo.hadm_id = c.hadm_id
LEFT JOIN cr ON cr.hadm_id = c.hadm_id
LEFT JOIN icu ON icu.hadm_id = c.hadm_id
LEFT JOIN src ON src.hadm_id = c.hadm_id;

/* ------------------------------ Summaries ------------------------------ */
\echo '== 1. ICU coverage of the 7-day window'
SELECT COUNT(*) AS admissions,
       COUNT(*) FILTER (WHERE icu_hrs > 0) AS with_icu_time_in_window,
       ROUND(100.0 * COUNT(*) FILTER (WHERE icu_hrs > 0) / COUNT(*), 1) AS pct,
       ROUND(percentile_cont(.5) WITHIN GROUP (ORDER BY icu_hrs)::numeric, 1) AS median_icu_hrs,
       ROUND(percentile_cont(.25) WITHIN GROUP (ORDER BY icu_hrs)::numeric, 1) AS q1,
       ROUND(percentile_cont(.75) WITHIN GROUP (ORDER BY icu_hrs)::numeric, 1) AS q3,
       COUNT(*) FILTER (WHERE first_icu_hrs > 6) AS icu_starts_after_6h
FROM uo_vs_cr;

\echo '== 1b. Creatinine AKI detected during ICU time (UO observable at detection)'
SELECT COUNT(*) AS cr_aki,
       COUNT(*) FILTER (WHERE EXISTS (SELECT 1 FROM uo_icu_win w WHERE w.hadm_id = v.hadm_id
                                      AND v.cr_onset > w.w_in AND v.cr_onset <= w.w_out)) AS detected_in_icu
FROM uo_vs_cr v WHERE cr_stage >= 1;

\echo '== 2. Urine entries by source (ICU time in window)'
SELECT source, COUNT(*) AS entries, COUNT(DISTINCT stay_id) AS stays,
       ROUND(SUM(value)::numeric) AS total_ml,
       COUNT(*) FILTER (WHERE value = 0) AS zero_entries,
       COUNT(*) FILTER (WHERE value < 0) AS negative_entries,
       COUNT(*) FILTER (WHERE value > 1000) AS entries_over_1000ml
FROM uo_entries GROUP BY source ORDER BY entries DESC;

\echo '== 3. Charting density and gaps per stay'
SELECT COUNT(*) AS stays,
       COUNT(*) FILTER (WHERE n_entries = 0) AS stays_without_any_uo,
       ROUND(percentile_cont(.5) WITHIN GROUP (ORDER BY icu_hrs / NULLIF(n_entries, 0))::numeric, 2) AS median_hrs_per_entry,
       ROUND(percentile_cont(.5) WITHIN GROUP (ORDER BY max_gap_internal)::numeric, 1) AS median_longest_gap,
       COUNT(*) FILTER (WHERE max_gap_internal > 6) AS stays_with_gap_over_6h,
       COUNT(*) FILTER (WHERE max_gap_internal > 12) AS stays_with_gap_over_12h
FROM uo_gaps WHERE icu_hrs >= 6;

\echo '== 4. Weight availability (needed for mL/kg/h)'
SELECT COUNT(*) AS stays, COUNT(*) FILTER (WHERE has_weight) AS with_weight,
       COUNT(*) FILTER (WHERE has_admit_weight) AS with_admit_weight,
       COUNT(*) FILTER (WHERE min_wt < 30 OR max_wt > 250) AS implausible_weight
FROM uo_weight;

\echo '== 5. UO-based vs creatinine-based AKI within 7 days (admissions with ICU time in window)'
SELECT (uo_stage >= 1) AS uo_aki, (cr_stage >= 1) AS cr_aki, COUNT(*)
FROM uo_vs_cr WHERE icu_hrs > 0 GROUP BY 1, 2 ORDER BY 1, 2;

\echo '== 5b. Maximum UO stage; evaluable admissions'
SELECT uo_stage, COUNT(*) FROM uo_vs_cr WHERE icu_hrs > 0 GROUP BY 1 ORDER BY 1;
SELECT COUNT(*) FILTER (WHERE n_uo_evaluable > 0) AS uo_evaluable, COUNT(*) AS with_icu FROM uo_vs_cr WHERE icu_hrs > 0;

\echo '== 6. Timing of first UO-defined AKI (hours from time zero and from first ICU hour)'
SELECT COUNT(*) AS uo_aki,
       ROUND(percentile_cont(.5) WITHIN GROUP (ORDER BY uo_onset)::numeric, 1) AS median_hrs_from_t0,
       COUNT(*) FILTER (WHERE uo_onset - first_icu_hrs <= 12) AS within_12h_of_icu_start,
       COUNT(*) FILTER (WHERE uo_onset <= 12) AS within_12h_of_t0
FROM uo_vs_cr WHERE uo_stage >= 1;

\echo '== 7. UO-only AKI (creatinine never met) by stage and urine source'
SELECT uo_stage, COUNT(*) AS n,
       COUNT(*) FILTER (WHERE any_foley) AS any_foley,
       COUNT(*) FILTER (WHERE any_noncath) AS any_void_or_intermittent
FROM uo_vs_cr WHERE uo_stage >= 1 AND cr_stage = 0 GROUP BY 1 ORDER BY 1;

\echo '== 8. Agreement by ICU timing group'
SELECT icu_timing_group, COUNT(*) AS with_icu,
       COUNT(*) FILTER (WHERE uo_stage >= 1) AS uo_aki, COUNT(*) FILTER (WHERE cr_stage >= 1) AS cr_aki,
       COUNT(*) FILTER (WHERE uo_stage >= 1 AND cr_stage >= 1) AS both
FROM uo_vs_cr WHERE icu_hrs > 0 GROUP BY 1 ORDER BY 1;
