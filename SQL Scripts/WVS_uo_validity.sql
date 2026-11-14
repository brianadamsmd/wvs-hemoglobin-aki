/* WVS - validity checks for urine-output-only AKI (run after WVS_uo_reliability.sql). Aggregates only. */
SET search_path TO wvs_v2, public;
DROP TABLE IF EXISTS uo_validity;
CREATE TABLE uo_validity AS
WITH crmax AS (
  SELECT k.hadm_id, MAX(cs.cr) AS max_cr
  FROM kdigo_series k JOIN creat_series cs ON cs.hadm_id = k.hadm_id AND cs.hrs = k.hrs
  WHERE k.hrs > 0 AND k.hrs <= 168 GROUP BY k.hadm_id),
wt AS (
  SELECT w.hadm_id, MAX(wd.weight) FILTER (WHERE wd.weight_type = 'admit') AS admit_wt
  FROM uo_icu_win w JOIN mimiciv_derived.weight_durations wd ON wd.stay_id = w.stay_id GROUP BY w.hadm_id),
gap AS (SELECT hadm_id, MAX(max_gap_internal) AS max_gap FROM uo_gaps GROUP BY hadm_id),
rrt AS (SELECT DISTINCT hadm_id FROM rrt_events)
SELECT v.*, c.baseline_cr, crmax.max_cr, crmax.max_cr / NULLIF(c.baseline_cr, 0) AS cr_ratio,
       crmax.max_cr - c.baseline_cr AS cr_rise, wt.admit_wt, gap.max_gap,
       a.hospital_expire_flag AS died, (rrt.hadm_id IS NOT NULL) AS any_rrt,
       EXTRACT(EPOCH FROM (a.dischtime - c.t0))/86400.0 AS postop_los_days,
       CASE WHEN v.uo_stage >= 1 AND v.cr_stage >= 1 THEN '3 both'
            WHEN v.cr_stage >= 1 THEN '2 creatinine only'
            WHEN v.uo_stage >= 1 THEN '1 urine output only' ELSE '0 neither' END AS aki_group
FROM uo_vs_cr v JOIN cohort c USING (hadm_id)
JOIN mimiciv_hosp.admissions a ON a.hadm_id = v.hadm_id
LEFT JOIN crmax ON crmax.hadm_id = v.hadm_id LEFT JOIN wt ON wt.hadm_id = v.hadm_id
LEFT JOIN gap ON gap.hadm_id = v.hadm_id LEFT JOIN rrt ON rrt.hadm_id = v.hadm_id
WHERE v.icu_hrs > 0;

\echo '== 9. Outcomes and creatinine change by AKI definition group (admissions with ICU time)'
SELECT aki_group, COUNT(*) AS n,
       ROUND(100.0 * AVG(died::int), 1) AS in_hosp_death_pct,
       COUNT(*) FILTER (WHERE any_rrt) AS rrt,
       ROUND(percentile_cont(.5) WITHIN GROUP (ORDER BY postop_los_days)::numeric, 1) AS median_postop_los_d,
       ROUND(percentile_cont(.5) WITHIN GROUP (ORDER BY cr_ratio)::numeric, 2) AS median_peak_cr_ratio,
       ROUND(percentile_cont(.5) WITHIN GROUP (ORDER BY cr_rise)::numeric, 2) AS median_peak_cr_rise,
       COUNT(*) FILTER (WHERE cr_rise >= 0.2) AS rise_ge_0_2
FROM uo_validity GROUP BY 1 ORDER BY 1;

\echo '== 10. UO-only vs neither: admission weight, longest charting gap'
SELECT aki_group, COUNT(*) AS n,
       ROUND(percentile_cont(.5) WITHIN GROUP (ORDER BY admit_wt)::numeric, 1) AS median_admit_wt,
       COUNT(*) FILTER (WHERE admit_wt >= 100) AS wt_ge_100,
       ROUND(percentile_cont(.5) WITHIN GROUP (ORDER BY max_gap)::numeric, 1) AS median_longest_gap_h,
       COUNT(*) FILTER (WHERE max_gap > 6) AS gap_over_6h,
       ROUND(percentile_cont(.5) WITHIN GROUP (ORDER BY icu_hrs)::numeric, 1) AS median_icu_hrs
FROM uo_validity GROUP BY 1 ORDER BY 1;

\echo '== 11. UO-only AKI: stage 1 confined to the first 12 h after time zero'
SELECT COUNT(*) FILTER (WHERE uo_onset <= 12) AS onset_le_12h, COUNT(*) AS uo_only
FROM uo_validity WHERE aki_group = '1 urine output only';
