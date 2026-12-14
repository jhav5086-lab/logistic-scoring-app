# @title Cell 3 · Score new data + drift report (OPTIONAL — cancel to skip)
# Uses the fitted FINAL_A + CALIB + LAYOUT from Cell 2.
# Requires: Cell 2 has run in THIS session (BUNDLE / LAYOUT / score_new_data exist).
#
# If you click "Cancel upload" on the file dialog, this cell exits cleanly and
# removes stale files so Cell 4 doesn't show a false "MATERIAL SHIFT" page
# from a previous dataset's scoring.

import io, os
import numpy as np, pandas as pd

# ---- 0. Guard ----
if "BUNDLE" not in globals() or "LAYOUT" not in globals() or "score_new_data" not in globals():
    raise RuntimeError(
        "BUNDLE / LAYOUT / score_new_data not found. Re-run Cell 2 first."
    )
if "_apply_calibration" not in globals():
    raise RuntimeError(
        "_apply_calibration not found — Cell 2 is the OLD version. Re-run Cell 2."
    )

# ---- 1. Load new data (OPTIONAL — cancel to skip) ----
SCORE_PATH = globals().get("SCORE_PATH", None)
new_df = None

if SCORE_PATH:
    new_df = pd.read_csv(SCORE_PATH)
    print(f"Loaded {SCORE_PATH}: {new_df.shape[0]:,} × {new_df.shape[1]}")
else:
    try:
        from google.colab import files
        print("Upload a new data file to score — OR click 'Cancel upload' to skip.")
        print("(Skipping is fine: Cell 4 will generate the PDF without a 'New-data' page.)")
        up = files.upload()
    except ImportError:
        up = {}

    if not up:
        # User cancelled — clean up stale state and exit cleanly
        print("\n[SKIP] No file uploaded — skipping scoring.")
        print("       Cell 3 complete. Run Cell 4 to generate the PDF report.")
        for _f in ["scores_new.csv", "drift_report.csv"]:
            _p = os.path.join(OUT_DIR, _f)
            if os.path.exists(_p):
                os.remove(_p)
                print(f"       [cleanup] removed stale {_f}")
        if "scored" in globals():
            del globals()["scored"]
            print(f"       [cleanup] cleared stale 'scored' variable from previous run")
        raise SystemExit(0)   # graceful exit — no traceback in Colab

    if len(up) > 1:
        raise ValueError(f"Upload exactly ONE file to score; got {list(up)}.")
    name = next(iter(up))
    new_df = pd.read_csv(io.BytesIO(up[name]))
    print(f"Loaded {name}: {new_df.shape[0]:,} × {new_df.shape[1]}")

# ---- 2. Schema check ----
required = list(LAYOUT["KEEP"])
present  = set(new_df.columns)
missing_required = [c for c in required if c not in present]
extra_in_score   = sorted(present - set(required) - {LAYOUT["TARGET"]})

if missing_required:
    raise ValueError(
        f"New data missing {len(missing_required)} required column(s): "
        f"{missing_required[:10]}" + ("..." if len(missing_required) > 10 else "")
    )
if extra_in_score:
    print(f"Note: {len(extra_in_score)} extra column(s) (ignored): "
          f"{extra_in_score[:10]}" + ("..." if len(extra_in_score) > 10 else ""))

# ---- 3. Score ----
scored = score_new_data(new_df, BUNDLE)
# CHOSEN was optimised on RAW out-of-fold scores, so it is applied to p_positive_raw.
# p_positive (calibrated) is for reading the probability; applying a raw-scale
# threshold to it would not match the reported precision/recall.
scored["predicted_class"] = (scored["p_positive_raw"] >= CHOSEN).astype(int)

# Training scores — dispatch works for Platt + isotonic + CALIB=None
train_raw = OOF["A"][COVERED]
train_cal = _apply_calibration(CALIB, train_raw) if CALIB is not None else train_raw
train_cal = np.clip(train_cal, 0, 1)

# ---- 4. Sanity checks ----
mean_p = scored["p_positive"].mean()
train_flagged = (train_raw >= CHOSEN).mean()
print(f"\nScored {len(scored):,} rows")
print(f"  mean p_positive (calibrated) = {mean_p:.4f}")
print(f"  training positive rate       = {prev:.4f}")
print(f"  gap                          = {mean_p - prev:+.4f}")
if abs(mean_p - prev) > 0.10:
    print("  WARNING: >10pp gap — check column mapping or drift below")
elif abs(mean_p - prev) > 0.05:
    print("  note: 5-10pp gap — likely drift (see report below)")

print(f"\nAt operating threshold {CHOSEN:.3f}:")
print(f"  flagged in new data = {scored['predicted_class'].mean():.1%}")
print(f"  flagged in training = {train_flagged:.1%}")

print(f"\nScore distribution (p_positive, calibrated):")
print(scored["p_positive"].describe().round(6).to_string())

# ---- 5. PSI helpers ----
def _psi(expected, actual, bins=10, eps=1e-6):
    e = np.asarray(expected, float); a = np.asarray(actual, float)
    e = e[~np.isnan(e)]; a = a[~np.isnan(a)]
    if len(e) < 10 or len(a) < 10: return np.nan
    qs = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(qs) < 3: return np.nan
    qs[0] = -np.inf; qs[-1] = np.inf
    e_bin = np.clip(np.digitize(e, qs[1:-1]), 0, len(qs) - 2)
    a_bin = np.clip(np.digitize(a, qs[1:-1]), 0, len(qs) - 2)
    e_cnt = np.bincount(e_bin, minlength=len(qs) - 1).astype(float)
    a_cnt = np.bincount(a_bin, minlength=len(qs) - 1).astype(float)
    e_pct = np.clip(e_cnt / e_cnt.sum(), eps, None)
    a_pct = np.clip(a_cnt / a_cnt.sum(), eps, None)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))

def _psi_cat(expected, actual, eps=1e-6):
    e = expected.astype(str).value_counts(normalize=True)
    a = actual.astype(str).value_counts(normalize=True)
    cats = sorted(set(e.index) | set(a.index))
    e_pct = np.array([e.get(c, 0.0) for c in cats]) + eps
    a_pct = np.array([a.get(c, 0.0) for c in cats]) + eps
    e_pct /= e_pct.sum(); a_pct /= a_pct.sum()
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))

def _psi_zero_inflated(train_col, new_col, eps=1e-6):
    """Fallback when quantile bins collapse: bins into {is-zero, is-not-zero}."""
    tr = pd.Series(train_col).dropna()
    nw = pd.Series(new_col).dropna()
    if len(tr) < 10 or len(nw) < 10: return np.nan
    e = np.array([(tr == 0).mean(), (tr != 0).mean()])
    a = np.array([(nw == 0).mean(), (nw != 0).mean()])
    e = np.clip(e, eps, None); a = np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))

def _why_nan(train_col, new_col):
    tr = pd.Series(train_col).dropna()
    nw = pd.Series(new_col).dropna()
    if len(tr) < 10: return "train has <10 non-missing values"
    if len(nw) < 10:
        return (f"new data has only {len(nw)} non-missing values "
                f"({100*(1-len(nw)/len(new_col)):.0f}% missing)")
    if tr.nunique() < 3: return f"train has <3 unique values ({tr.nunique()})"
    if nw.nunique() < 3: return f"new data has <3 unique values ({nw.nunique()})"
    qs = np.unique(np.quantile(tr, np.linspace(0, 1, 11)))
    if len(qs) < 3:
        zf = (tr == 0).mean() if (tr == 0).any() else 0
        return f"quantile bins collapsed — {zf:.0%} zero in train (zero-inflated)"
    return "unable to build bins"

# ---- 6. Per-feature PSI ----
rows = []
for c in LAYOUT["KEEP"]:
    if c not in new_df.columns:
        rows.append({"feature": c, "kind": "MISSING", "psi": np.nan,
                     "note": "column not present in new data"})
        continue
    if pd.api.types.is_numeric_dtype(raw[c]) and not pd.api.types.is_bool_dtype(raw[c]):
        psi = _psi(raw[c].values, new_df[c].values)
        note = ""
        if not np.isfinite(psi):
            psi = _psi_zero_inflated(raw[c].values, new_df[c].values)
            if np.isfinite(psi):
                note = "zero-inflated: 2-bin PSI fallback"
            else:
                note = _why_nan(raw[c].values, new_df[c].values)
        rows.append({"feature": c, "kind": "numeric", "psi": psi, "note": note})
    else:
        psi = _psi_cat(raw[c], new_df[c])
        rows.append({"feature": c, "kind": "categorical", "psi": psi,
                     "note": "" if np.isfinite(psi) else "one side empty"})

# ---- 7. Score PSI (raw→raw and calibrated→calibrated) ----
score_rows = [
    {"feature": "__score__ (raw → raw)", "kind": "prediction",
     "psi": _psi(train_raw, scored["p_positive_raw"].values),
     "note": "raw OOF train vs raw new"},
    {"feature": "__score__ (calibrated → calibrated)", "kind": "prediction",
     "psi": _psi(train_cal, scored["p_positive"].values),
     "note": "calibrated OOF train vs calibrated new"},
]
drift_features = pd.DataFrame(rows).sort_values("psi", ascending=False, na_position="last")
drift_score    = pd.DataFrame(score_rows)

# ---- 8. Report ----
print("\n" + "=" * 78)
print("DRIFT REPORT (PSI): train vs new data — per feature")
print("=" * 78)
print(drift_features.round(4).to_string(index=False))

print("\n" + "=" * 78)
print("DRIFT REPORT (PSI): the score itself")
print("=" * 78)
print(drift_score.round(4).to_string(index=False))
print("\n  Rule of thumb:  <0.10 stable | 0.10-0.25 investigate | >0.25 large shift")

bad = drift_features[(drift_features["psi"] > 0.25) & (drift_features["kind"] != "MISSING")]
if len(bad):
    print(f"\nPSI > 0.25 on {len(bad)} feature(s) — investigate:")
    for _, r in bad.iterrows():
        print(f"  {r['feature']}: PSI = {r['psi']:.3f}")
else:
    print("\nNo feature exceeds PSI 0.25 — inputs look stable")

nan_feats = drift_features[drift_features["psi"].isna()]
if len(nan_feats):
    print(f"\nPSI could not be computed for {len(nan_feats)} feature(s):")
    for _, r in nan_feats.iterrows():
        print(f"  {r['feature']}: {r['note']}")

missing = drift_features[drift_features["kind"] == "MISSING"]
if len(missing):
    print(f"\nWARNING: {len(missing)} required column(s) missing: "
          f"{missing['feature'].tolist()}")

# ---- 9. Save ----
out_scores = os.path.join(OUT_DIR, "scores_new.csv")
out_drift  = os.path.join(OUT_DIR, "drift_report.csv")
safe_scores(scored).to_csv(out_scores, index=False)
pd.concat([drift_score, drift_features], ignore_index=True).to_csv(out_drift, index=False)
print(f"\nSaved:\n  {out_scores}\n  {out_drift}")

# ---- 10. Preview ----
preview_cols = (["id"] if "id" in scored.columns else []) + \
               ["p_positive_raw", "p_positive", "predicted_class"]
print(f"\nFirst 5 scored rows:")
print(scored[preview_cols].head().round(6).to_string(index=False))
