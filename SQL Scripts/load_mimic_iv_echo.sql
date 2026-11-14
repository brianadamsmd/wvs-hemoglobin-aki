/* ============================================================================
 Load MIMIC-IV-ECHO v1.0.1 tabular files (no DICOMs) into schema mimiciv_echo.

 Source folder: /Volumes/Media Drive/mimic_data/mimic_echo
   structured-measurement.csv.gz  (SHA-256 verified)
   echo-record-list.csv           (SHA-256 verified)
   echo-study-list.csv            (checksum differs from SHA256SUMS.txt; file is
                                   complete: 7,228 studies + header)

 Run:
   psql -h localhost -d mimiciv -v ON_ERROR_STOP=1 \
        -f "SQL Scripts/load_mimic_iv_echo.sql"

 Structured measurements are long format (one row per study x measurement);
 measurement_id identifies the echo study and measurement_datetime is its
 date-shifted time on the same axis as the rest of MIMIC-IV.
 ============================================================================ */

\timing on
DROP SCHEMA IF EXISTS mimiciv_echo CASCADE;
CREATE SCHEMA mimiciv_echo;

CREATE TABLE mimiciv_echo.structured_measurement (
  subject_id integer, measurement_id bigint, measurement_datetime timestamp,
  test_type text, measurement text, measurement_description text, result text, unit text
);
\copy mimiciv_echo.structured_measurement FROM PROGRAM 'gzcat "/Volumes/Media Drive/mimic_data/mimic_echo/structured-measurement.csv.gz"' WITH (FORMAT csv, HEADER true)

CREATE TABLE mimiciv_echo.echo_study_list (
  subject_id integer, study_id bigint, study_datetime timestamp, measurement_id bigint,
  measurement_datetime timestamp, note_id text, note_seq integer, note_charttime timestamp
);
\copy mimiciv_echo.echo_study_list FROM '/Volumes/Media Drive/mimic_data/mimic_echo/echo-study-list.csv' WITH (FORMAT csv, HEADER true)

CREATE TABLE mimiciv_echo.echo_record_list (
  subject_id integer, study_id bigint, acquisition_datetime timestamp, dicom_filepath text
);
\copy mimiciv_echo.echo_record_list FROM '/Volumes/Media Drive/mimic_data/mimic_echo/echo-record-list.csv' WITH (FORMAT csv, HEADER true)

CREATE INDEX sm_subject_meas_idx ON mimiciv_echo.structured_measurement (measurement, subject_id, measurement_datetime);
ANALYZE mimiciv_echo.structured_measurement;

-- LVEF per echo study (numeric where a number is reported; lvef_upper gives the
-- upper bound of a reported range, e.g., 55-60%)
CREATE TABLE mimiciv_echo.lvef AS
SELECT s.subject_id, s.measurement_id, s.measurement_datetime, s.test_type,
       NULLIF(regexp_replace(s.result, '[^0-9.]', '', 'g'), '')::numeric AS lvef,
       NULLIF(regexp_replace(u.result, '[^0-9.]', '', 'g'), '')::numeric AS lvef_upper,
       s.result AS lvef_raw
FROM mimiciv_echo.structured_measurement s
LEFT JOIN mimiciv_echo.structured_measurement u
  ON u.measurement_id = s.measurement_id AND u.measurement = 'lvef_upper'
WHERE s.measurement = 'lvef';
-- Plausibility: LVEF outside 5-90% is treated as missing (3 four-digit and
-- 36 single-digit entries); upper bound kept only if >= lower bound and <= 90.
-- lvef_point = midpoint of a reported range, otherwise the reported value.
UPDATE mimiciv_echo.lvef SET lvef = NULL WHERE lvef < 5 OR lvef > 90;
UPDATE mimiciv_echo.lvef SET lvef_upper = NULL WHERE lvef_upper > 90 OR lvef_upper < lvef OR lvef IS NULL;
ALTER TABLE mimiciv_echo.lvef ADD COLUMN lvef_point numeric;
UPDATE mimiciv_echo.lvef SET lvef_point = CASE WHEN lvef_upper IS NOT NULL THEN (lvef + lvef_upper)/2 ELSE lvef END;
CREATE INDEX lvef_subject_idx ON mimiciv_echo.lvef (subject_id, measurement_datetime);

SELECT COUNT(*) AS rows FROM mimiciv_echo.structured_measurement;
SELECT COUNT(*) AS studies, COUNT(lvef) AS numeric_lvef, COUNT(*) FILTER (WHERE lvef_raw IS NULL OR lvef_raw='') AS blank,
       MIN(lvef_point), PERCENTILE_CONT(.5) WITHIN GROUP (ORDER BY lvef_point) AS median_lvef, MAX(lvef_point)
FROM mimiciv_echo.lvef;
