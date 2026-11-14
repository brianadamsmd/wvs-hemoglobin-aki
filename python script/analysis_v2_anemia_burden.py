"""
WVS v2 exploratory analysis: postoperative anemia BURDEN and TRAJECTORY as
predictors of KDIGO creatinine AKI after vascular surgery (MIMIC-IV).

Exploratory: specified after the primary results, before any anemia-burden
outcome model was run. Reuses the cohort, AKI onset and covariates of analysis_v2_temporal.py.
Output: aggregate tables only, in results_v2/ (files 12_*).

Run:
    ~/.venvs/wvs_v2/bin/python "python script/analysis_v2_anemia_burden.py" --describe
        exposure distributions only (no outcome models)
    ~/.venvs/wvs_v2/bin/python "python script/analysis_v2_anemia_burden.py" --primary 7|8 --cardiac either|both
        full models

Hemoglobin curve
  CBC hemoglobin drawn after the end of surgery, linearly interpolated between
  draws; the last value is carried forward for at most 24 h, after which no
  burden accrues until the next draw. The curve starts at the first
  postoperative draw. At each moment at risk only hemoglobin drawn before that
  moment contributes, so exposure always precedes the outcome.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
from lifelines import CoxPHFitter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_v2_temporal import (  # noqa: E402
    COVARIATES, DSN, HORIZON, OUT, aki_summary, fmt, landmark_cohort, load, logit, read,
)

CARRY_HRS = 24.0
GRID_HRS = 6.0      # exposures are updated at every draw and at least every 6 h
LAG_HRS = 24.0
STATIC = ["age", "male", "baseline_cr", "nonelective", "charlson", "hx_chf", "hx_ckd",
          "pg_evar", "pg_bypass", "pg_carotid", "pg_pvi"]
TIME_VARYING = ["icu_so_far", "rbc_so_far", "vaso_so_far", "log_map65_so_far"]


# --------------------------------------------------------------------------
# Hemoglobin curve arithmetic
# --------------------------------------------------------------------------
def seg_below(a, b, va, vb, thr):
    """Hours and area (g/dL x h) below thr for a linear segment from (a, va) to (b, vb)."""
    length = b - a
    da, db = thr - va, thr - vb          # positive = below threshold
    if da >= 0 and db >= 0:
        return length, (da + db) / 2 * length
    if da <= 0 and db <= 0:
        return 0.0, 0.0
    if da > 0:                            # starts below, crosses up
        hb = da / (da - db) * length
        return hb, da / 2 * hb
    hb = db / (db - da) * length          # starts above, crosses down
    return hb, db / 2 * hb


def burden_upto(t_arr, v_arr, t, thr):
    """Hours and area below thr of the interpolated curve from the first draw up to time t."""
    hours = area = 0.0
    for i, a in enumerate(t_arr):
        if a >= t:
            break
        va = v_arr[i]
        if i + 1 < len(t_arr):
            b, vb = t_arr[i + 1], v_arr[i + 1]
        else:
            b, vb = a + CARRY_HRS, va
        end = min(b, t)
        if end <= a:
            continue
        v_end = va + (vb - va) * (end - a) / (b - a)
        h, ar = seg_below(a, end, va, v_end, thr)
        hours, area = hours + h, area + ar
    return hours, area


def value_at(t_arr, v_arr, x):
    """Interpolated hemoglobin at time x from draws up to x (NaN if none or beyond carry-forward)."""
    if len(t_arr) == 0 or x < t_arr[0] or x > t_arr[-1] + CARRY_HRS:
        return np.nan
    if x >= t_arr[-1]:
        return v_arr[-1]
    return float(np.interp(x, t_arr, v_arr))


def exposures_at(t_arr, v_arr, s):
    """All prespecified exposures, using only draws taken before time s."""
    k = np.searchsorted(t_arr, s, side="left")      # draws strictly before s
    tt, vv = t_arr[:k], v_arr[:k]
    out = {}
    for thr in (7, 8, 10):
        h, ar = burden_upto(tt, vv, s, thr)
        out[f"hrs_below{thr}"] = h / 24.0           # per 24 h
        out[f"area_below{thr}"] = ar / 24.0         # g/dL x days
    out["area_below9"] = burden_upto(tt, vv, s, 9)[1] / 24.0
    v_now, v_prior = value_at(tt, vv, s), value_at(tt, vv, max(s - 24.0, tt[0] if len(tt) else s))
    out["decline_24h"] = (v_prior - v_now) if np.isfinite(v_now) and np.isfinite(v_prior) else 0.0
    out["running_nadir"] = float(vv.min()) if len(vv) else np.nan
    out["n_hgb_so_far"] = int(k)
    return out


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def cardiac_flags():
    """Coronary disease (ICD) and reduced EF, echo first: LVEF <40% on the most recent
    MIMIC-IV-ECHO study within 1 year before surgery; if none, coded HFrEF."""
    with psycopg.connect(DSN) as con:
        return read(con, "SELECT hadm_id, chd, low_ef AS hfref FROM wvs_v2.cardiac_flags").set_index("hadm_id").astype(int)


def build_long(d, aki, lag=0.0):
    """Counting-process rows; exposures evaluated at (interval start - lag)."""
    c = d["cohort"].set_index("hadm_id").join(aki)
    hgb_by = {k: (g.hrs.to_numpy(), g.hgb.to_numpy())
              for k, g in d["hgb"][d["hgb"].hrs <= HORIZON].sort_values(["hadm_id", "hrs"]).groupby("hadm_id")}
    rbc = d["rbc"].groupby("hadm_id").hrs.apply(np.sort).to_dict()
    icu_in = d["icu"].groupby("hadm_id").in_hrs.apply(np.sort).to_dict()
    ned_start = d["ned"].groupby("hadm_id").start_hrs.min().to_dict()
    m = d["map"][d["map"].map_value < 65]
    m_by = {k: g for k, g in m.groupby("hadm_id")}

    rows, skipped = [], 0
    for hid, r in c.iterrows():
        if hid not in hgb_by:
            continue
        t_arr, v_arr = hgb_by[hid]
        start = t_arr[0]
        stop_all = min(HORIZON, float(r.end_hrs))
        event_time = r.aki_onset_hrs if pd.notna(r.aki_onset_hrs) and r.aki_onset_hrs <= stop_all else None
        end = event_time if event_time is not None else stop_all
        if end <= start:
            skipped += int(event_time is not None)
            continue
        icu_t = icu_in.get(hid, np.array([]))
        grid = np.arange(start, end, GRID_HRS)
        cuts = sorted({float(x) for x in list(grid) + list(t_arr) + list(icu_t) if start <= x < end})
        rbc_t = rbc.get(hid, np.array([]))
        mg = m_by.get(hid)
        for i, s in enumerate(cuts):
            e = cuts[i + 1] if i + 1 < len(cuts) else end
            if e <= s:
                continue
            ex = exposures_at(t_arr, v_arr, s - lag) if s - lag >= start else \
                {**{k: 0.0 for k in ["hrs_below7", "hrs_below8", "hrs_below10", "area_below7",
                                     "area_below8", "area_below10", "area_below9", "decline_24h"]},
                 "running_nadir": np.nan, "n_hgb_so_far": 0}
            map65 = 0.0
            if mg is not None:
                mm = mg[mg.start_hrs < s]
                map65 = float(np.minimum(mm.dur_hrs, s - mm.start_hrs).sum())
            rows.append({
                "id": hid, "subject_id": r.subject_id, "start": s, "stop": e,
                "event": int(event_time is not None and e == end), **ex,
                "icu_so_far": int((icu_t <= s).any()), "rbc_so_far": int((rbc_t <= s).any()),
                "vaso_so_far": int(ned_start.get(hid, np.inf) <= s), "log_map65_so_far": np.log1p(map65),
                "age": r.age, "male": r.male, "baseline_cr": r.baseline_cr, "nonelective": r.nonelective,
                "charlson": r.charlson, "hx_chf": r.hx_chf, "hx_ckd": r.hx_ckd,
                "pg_evar": int(r.proc_group == "EVAR"),
                "pg_bypass": int(r.proc_group == "Open peripheral bypass"),
                "pg_carotid": int(r.proc_group == "Carotid (CEA/CAS)"),
                "pg_pvi": int(r.proc_group == "Peripheral endovascular"),
            })
    return pd.DataFrame(rows), skipped


def cox(long, exposure, label, extra=(), subset=None):
    df = long if subset is None else long[subset]
    cols = [exposure, *extra, *STATIC, *TIME_VARYING]
    df = df.dropna(subset=cols)
    fit = CoxPHFitter().fit(df[cols + ["subject_id", "start", "stop", "event"]], duration_col="stop",
                            event_col="event", entry_col="start", cluster_col="subject_id", robust=True)
    s = fit.summary
    out = []
    for term in [exposure, *[x for x in extra if ":" in x or x.startswith("x_")]]:
        out.append({"model": label, "term": term, "HR": s.loc[term, "exp(coef)"],
                    "CI_low": s.loc[term, "exp(coef) lower 95%"], "CI_high": s.loc[term, "exp(coef) upper 95%"],
                    "p": s.loc[term, "p"], "admissions": df.id.nunique(), "events": int(df.event.sum())})
    return out


# --------------------------------------------------------------------------
def describe(d, aki, flags):
    """Exposure distributions over the whole 7-day window; no outcome information."""
    long, _ = build_long(d, aki.iloc[0:0])          # outcome removed: everyone followed to 7 d / discharge
    last = long.sort_values("stop").groupby("id").tail(1).set_index("id").join(flags)
    rows = []
    for name, sub in [("All", last), ("Coronary disease or HFrEF", last[(last.chd == 1) | (last.hfref == 1)]),
                      ("Coronary disease and HFrEF", last[(last.chd == 1) & (last.hfref == 1)])]:
        for col, lab in [("hrs_below7", "Days with Hgb <7"), ("hrs_below8", "Days with Hgb <8"),
                         ("hrs_below10", "Days with Hgb <10"), ("area_below9", "Area below 9 (g/dL x days)"),
                         ("decline_24h", "Last 24-h decline (g/dL)")]:
            x = sub[col]
            rows.append({"group": name, "n": len(sub), "exposure": lab, "any_pct": round(100 * (x > 0).mean(), 1),
                         "median": round(x.median(), 2), "p75": round(x.quantile(.75), 2),
                         "p90": round(x.quantile(.90), 2)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "12_anemia_exposure_distributions.csv", index=False)
    return out


def models(d, aki, flags, primary, cardiac_def):
    long, skipped = build_long(d, aki)
    lagged, _ = build_long(d, aki, lag=LAG_HRS)
    f = flags.reindex(long.id).to_numpy()
    sub = (f[:, 0] == 1) | (f[:, 1] == 1) if cardiac_def == "either" else (f[:, 0] == 1) & (f[:, 1] == 1)
    long["cardiac"] = sub.astype(int)
    tag = lambda thr: "PRIMARY" if thr == primary else "secondary"  # noqa: E731

    res = []
    for thr in (7, 8):
        res += cox(long, f"hrs_below{thr}", f"{tag(thr)}: days with Hgb <{thr} (per day)")
        res += cox(lagged, f"hrs_below{thr}", f"{tag(thr)} lag 24 h: days with Hgb <{thr}")
        res += cox(long, f"hrs_below{thr}", f"{tag(thr)} + running nadir", extra=("running_nadir",))
        res += cox(long, f"hrs_below{thr}", f"{tag(thr)} + number of draws", extra=("n_hgb_so_far",))
    res += cox(long, "area_below9", "secondary: area below 9 (per g/dL x day)")
    res += cox(lagged, "area_below9", "secondary lag 24 h: area below 9")
    res += cox(long, "decline_24h", "secondary: 24-h decline (per 1 g/dL fall)")
    res += cox(lagged, "decline_24h", "secondary lag 24 h: 24-h decline")

    for expo in ("hrs_below10", "area_below10"):
        long[f"x_{expo}"] = long[expo] * long.cardiac
        res += cox(long, expo, f"cardiac ({cardiac_def}) interaction: {expo}", extra=("cardiac", f"x_{expo}"))
        res += cox(long, expo, f"cardiac ({cardiac_def}) subgroup only: {expo}", subset=long.cardiac == 1)
        res += cox(long, expo, f"non-cardiac only: {expo}", subset=long.cardiac == 0)
    out = fmt(pd.DataFrame(res))
    out["note"] = f"{skipped} AKI cases occurred before the first postoperative hemoglobin and were not at risk"
    out.to_csv(OUT / "13_anemia_burden_cox.csv", index=False)

    # Supporting 48-h landmark: exposures over 0-48 h -> new AKI 48 h to day 7
    lm, _ = landmark_cohort(d, aki, 48)
    hgb = d["hgb"][d["hgb"].hrs <= 48].sort_values(["hadm_id", "hrs"])
    ex = {hid: exposures_at(g.hrs.to_numpy(), g.hgb.to_numpy(), 48.0) for hid, g in hgb.groupby("hadm_id")}
    lm = lm.join(pd.DataFrame.from_dict(ex, orient="index"), on="hadm_id")
    lm["drop_from_preop"] = lm.preop_hgb - lm.nadir_L
    other = 8 if primary == 7 else 7
    lres = []
    for expo, lab in [(f"hrs_below{primary}", f"PRIMARY: days with Hgb <{primary}, 0-48 h"),
                      (f"hrs_below{other}", f"secondary: days with Hgb <{other}, 0-48 h"),
                      ("area_below9", "secondary: area below 9, 0-48 h"),
                      ("drop_from_preop", "secondary: drop from preop to 48-h nadir (g/dL)")]:
        lres += logit(lm, expo, f"landmark 48 h | {lab}", COVARIATES)[1]
    fmt(pd.DataFrame(lres)).to_csv(OUT / "14_anemia_burden_landmark.csv", index=False)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--describe", action="store_true")
    ap.add_argument("--primary", type=int, choices=[7, 8])
    ap.add_argument("--cardiac", choices=["either", "both"])
    a = ap.parse_args()
    d = load()
    aki = aki_summary(d["kdigo"])
    flags = cardiac_flags()
    pd.set_option("display.width", 200, "display.max_columns", 20)
    if a.describe:
        print(describe(d, aki, flags).to_string(index=False))
        return
    if a.primary is None or a.cardiac is None:
        sys.exit("Outcome models need --primary 7|8 and --cardiac either|both (prespecified choices).")
    print(models(d, aki, flags, a.primary, a.cardiac).to_string(index=False))
    print(pd.read_csv(OUT / "14_anemia_burden_landmark.csv").to_string(index=False))


if __name__ == "__main__":
    main()
