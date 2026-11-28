# Postoperative hemoglobin and acute kidney injury after major vascular surgery (MIMIC-IV)

Analysis code for the study "Low postoperative hemoglobin is not associated with subsequent acute kidney injury after major vascular surgery."

This repository contains **code only**. It contains no MIMIC data and no patient-level results. The data are available to credentialed users from PhysioNet under the PhysioNet Credentialed Health Data Use Agreement. All scripts read a local copy of the databases and write only aggregate results.

## Data required (PhysioNet credentialed access)

| Source | Version | Schemas / tables read |
|---|---|---|
| [MIMIC-IV](https://doi.org/10.13026/kpb9-mt58) | 3.1 | `mimiciv_hosp`: admissions, patients, diagnoses_icd, procedures_icd, labevents, transfers, poe (red cell product orders). `mimiciv_icu`: icustays, chartevents, inputevents, outputevents, procedureevents |
| [MIMIC Code Repository](https://github.com/MIT-LCP/mimic-code) derived concepts | built on MIMIC-IV 3.1 | `mimiciv_derived`: kdigo_stages, urine_output, weight_durations, charlson, norepinephrine_equivalent_dose (urine-output checks also use kdigo_uo) |
| [MIMIC-IV-Echo](https://doi.org/10.13026/307c-mr50) | 1.0.1 | structured-measurement, echo-study-list and echo-record-list CSVs, loaded into `mimiciv_echo` |

## Software

PostgreSQL 18; Python 3.11 with the packages in `requirements.txt`.

```
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

## Configuration

| Setting | Default | Override |
|---|---|---|
| Database connection | `host=localhost dbname=mimiciv` (local user) | environment variable `WVS_DSN` (libpq connection string) |
| MIMIC-IV-Echo CSV folder | a local folder | edit the three `\copy` paths in `SQL Scripts/load_mimic_iv_echo.sql` |

## Run

From the repository folder:

```
python "python script/run_master_pipeline.py"            # build the cohort (SQL), then all analyses, tables and figures
python "python script/run_master_pipeline.py" --skip-sql # analyses only, database already built
```

The SQL step runs `SQL Scripts/00_WVS_master_pipeline.sql`, which loads MIMIC-IV-Echo if needed, builds the cohort, KDIGO staging and time-stamped hemoglobin, creatinine, transfusion, vasopressor and blood pressure series in schema `wvs_v2`, the cardiac subgroup flags, and descriptive urine-output checks.

## Outputs (`results_v2/`, aggregate only)

| Script | Output |
|---|---|
| `analysis_v2_temporal.py` | cohort flow; AKI by operation; AKI definition checks; 24-, 48- and 72-hour landmark models and sensitivity analyses; time-varying Cox model; baseline creatinine windows; transfusion from red cell orders |
| `analysis_v2_anemia_burden.py` | anemia burden and trajectory (time below thresholds, area, decline) |
| `analysis_v2_severity.py` | severe AKI (stage 2-3, stage 3, renal replacement therapy, progression from stage 1) |
| `analysis_v2_procedure_interaction.py` | hemoglobin by index operation interaction |
| `analysis_v2_open_endovascular.py` | open vs endovascular repair, separate models |
| `analysis_v2_reporting.py` | unadjusted estimates, follow-up, missing data, calendar period and ICD revision |
| `run_master_pipeline.py` | Table I, forest plot data, figures (TIFF, 300 dpi), and `manuscript_numbers.json` (every number quoted in the manuscript) |

Analyses specified after the primary results (anemia burden, severe AKI, index-operation interaction, open vs endovascular repair) are labeled exploratory in the code and the manuscript.

## Citation

If you use this code, please cite the article (citation to be added on publication) and the data sources: MIMIC-IV (version 3.1), the MIMIC-IV paper (Johnson AEW et al. Sci Data 2023;10:1), MIMIC-IV-Echo (version 1.0.1), PhysioNet, and the MIMIC Code Repository (Johnson AEW et al. J Am Med Inform Assoc 2018;25:32-9).
