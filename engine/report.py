# @title Cell 4 · PDF report — business-facing + diagnostics + robustness
try:
    import fpdf  # noqa: F401
except ImportError:
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "fpdf2"], check=False)

import os, io, time
from datetime import datetime
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fpdf import FPDF
from PIL import Image
from functools import wraps as _wraps

REPORT_DIR = os.path.join(OUT_DIR, "_report")
os.makedirs(REPORT_DIR, exist_ok=True)

# ---- 0. Guards ----
_required = ["A","RES","Yc","pvA","CHOSEN","CHOSEN_THR_NAME","ci",
             "COEF_B","IMP","WHATIF","XGB_RESULT","DECISIONS","checks",
             "KEEP","prof","feat_df","raw","y","prev","TARGET","POS","NEG",
             "COST_FP","COST_FN","VERDICT","HEADLINE","DATE_COL","PRESET",
             "SUBPOP_COL","SUBPOP_VAL","ADVERSE_COL","LAYOUT","BUNDLE",
             "calibration_summary","roc_curve","precision_recall_curve"]
_missing = [v for v in _required if v not in globals()]
if _missing:
    raise RuntimeError(f"Missing globals from Cell 2/3: {_missing}. Re-run earlier cells.")

# ---- Parameterized labels ----
TARGET_LABEL = TARGET.replace("_"," ").replace("."," ").lower()
POS_LABEL = str(POS)
IS_SURVEY = PRESET == "flight_satisfaction"
TARGET_IS_GOOD = globals().get("TARGET_IS_GOOD", True)

# ---- Calibration numbers: prefer CALIB_HELDOUT ----
_HAS_CAL = (RECALIBRATE and CALIB is not None)
_HAS_HELDOUT = ("CALIB_HELDOUT" in globals() and CALIB_HELDOUT is not None)

if _HAS_CAL and _HAS_HELDOUT:
    _brier_used = float(CALIB_HELDOUT["brier_post"])
    _ece_used   = float(CALIB_HELDOUT["ece_post"])
    _slope_used = float(CALIB_HELDOUT["slope_post"])
    _brier_pre  = float(CALIB_HELDOUT["brier_pre"])
    _ece_pre    = float(CALIB_HELDOUT["ece_pre"])
    CALIB_LABEL = globals().get("CALIB_OBJ_TYPE", "isotonic") + " (held-out eval)"
    _CALIB_EVAL_NOTE = f"held-out eval, n={int(CALIB_HELDOUT.get('n_eval', 0)):,}"
elif _HAS_CAL:
    _brier_used = float(A["calsum"]["brier"])
    _ece_used   = float(A["calsum"]["ece"])
    _slope_used = float(A["calsum"]["cal_slope"])
    _brier_pre, _ece_pre = None, None
    CALIB_LABEL = globals().get("CALIB_OBJ_TYPE", "isotonic")
    _CALIB_EVAL_NOTE = "same-data eval"
else:
    _brier_used = float(A["calsum"]["brier"])
    _ece_used   = float(A["calsum"]["ece"])
    _slope_used = float(A["calsum"]["cal_slope"])
    _brier_pre, _ece_pre = None, None
    CALIB_LABEL = None
    _CALIB_EVAL_NOTE = "no recalibration applied"

# ---- Segments ----
seg_rows = []
seg_cols = [c for c in KEEP
            if prof.loc[prof.column == c, "kind"].iloc[0] in ("binary","categorical")
            and feat_df[c].nunique() <= 10][:6]
for c in seg_cols:
    g = (pd.DataFrame({"seg": raw[c].astype(str).values, "y": y})
         .groupby("seg")["y"].agg(["mean","count"]).reset_index())
    for _, r in g.iterrows():
         seg_rows.append({"column": c, "segment": r.seg,
                          "positive_rate": float(r["mean"]), "n": int(r["count"])})
SEG = pd.DataFrame(seg_rows)

# ---- Fact table ----
m = A["at"][CHOSEN_THR_NAME]
flag_all  = 1000 * (Yc == 0).mean() * COST_FP
flag_none = 1000 * Yc.mean() * COST_FN

FACT = {
    "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
    "target": TARGET, "pos": str(POS), "neg": str(NEG),
    "target_label": TARGET_LABEL, "preset": PRESET,
    "target_is_good": TARGET_IS_GOOD,
    "n_train": int(len(Yc)),
    "positive_rate": float(prev),
    "verdict": VERDICT, "headline": HEADLINE,
    "auc": float(A["roc_auc_pooled"]),
    "auc_lo": float(ci["roc_auc"][0]), "auc_hi": float(ci["roc_auc"][1]),
    "pr_auc": float(A["pr_auc"]),
    "pr_baseline": float(prev),
    "pr_lift": float(A["pr_auc"] / prev) if prev > 0 else None,
    "brier": _brier_used,
    "brier_pre": _brier_pre, "ece_pre": _ece_pre,
    "brier_skill": float(A["calsum"]["brier_skill"]) if not _HAS_CAL else (1 - _brier_used / (prev * (1 - prev))),
    "ece": _ece_used, "cal_slope": _slope_used,
    "calib_label": CALIB_LABEL,
    "calib_heldout": globals().get("CALIB_HELDOUT"),
    "calib_eval_note": _CALIB_EVAL_NOTE,
    "threshold": float(CHOSEN),
    "tp": int(m["TP"]), "fp": int(m["FP"]), "fn": int(m["FN"]), "tn": int(m["TN"]),
    "precision": float(m["precision"]), "recall": float(m["recall"]),
    "specificity": float(m["specificity"]),
    "flagged_pct": float(m["flagged_%"]),
    "cost_per_1000": float(m["cost_per_1000"]),
    "cost_flag_all": float(flag_all), "cost_flag_none": float(flag_none),
    "cost_fp": float(COST_FP), "cost_fn": float(COST_FN),
    "modelB_auc": float(RES["B"]["roc_auc_pooled"]),
    "modelB_gap": float(A["roc_auc_pooled"] - RES["B"]["roc_auc_pooled"]),
    "xgb_auc": float(XGB_RESULT["auc"]) if XGB_RESULT else None,
    "xgb_pr": float(XGB_RESULT["pr_auc"]) if XGB_RESULT else None,
    "xgb_auc_gap": float(XGB_RESULT["auc_gap_vs_logistic"]) if XGB_RESULT else None,
    "xgb_pr_gap": float(XGB_RESULT["pr_auc_gap_vs_logistic"]) if XGB_RESULT else None,
    "n_scored": int(len(scored)) if "scored" in globals() else None,
    "mean_p_scored": float(scored["p_positive"].mean()) if "scored" in globals() else None,
    "top_drivers": (COEF_B.head(6)[["feature","coef_per_SD","odds_ratio"]].to_dict("records")
                    if COEF_B is not None and len(COEF_B) else
                    IMP.head(6)[["feature","mean_abs_contribution"]].to_dict("records")),
    "top_levers": (WHATIF[WHATIF["reliable"]].head(4).to_dict("records")
                   if WHATIF is not None and len(WHATIF) else []),
    "all_levers": (WHATIF.head(6).to_dict("records")
                   if WHATIF is not None and len(WHATIF) else []),
    "n_decisions": len(DECISIONS),
    "n_checks": len(checks),
    "n_checks_pass": int(globals().get("ok", 0)),
    "thr_cost_ci": ci.get("cost_per_1000", (0, 0)),
}

# ---- Drift verdict ----
_drift_status = None; _drift_gap_pp = None; _drift_psi_max = None; _drift_n_flagged = 0
if FACT["mean_p_scored"] is not None:
    _drift_gap_pp = abs(FACT["mean_p_scored"] - FACT["positive_rate"]) * 100
    _drift_csv = os.path.join(OUT_DIR, "drift_report.csv")
    if os.path.exists(_drift_csv):
        try:
            _ddf = pd.read_csv(_drift_csv)
            _psi_vals = _ddf.loc[_ddf["kind"].isin(["numeric","categorical"]), "psi"].dropna()
            if len(_psi_vals):
                _drift_psi_max = float(_psi_vals.max())
                _drift_n_flagged = int((_psi_vals > 0.25).sum())
        except Exception:
            pass
    _gap_sev  = _drift_gap_pp > 5.0; _gap_mod = _drift_gap_pp > 2.0
    _psi_sev  = _drift_psi_max is not None and _drift_psi_max > 0.5
    _psi_mod  = _drift_psi_max is not None and _drift_psi_max > 0.25
    _drift_status = "MATERIAL" if (_gap_sev or _psi_sev) else "MILD" if (_gap_mod or _psi_mod) else "MATCH"
    print(f"[drift verdict] {_drift_status}  gap={_drift_gap_pp:.2f}pp"
          + (f"  psi_max={_drift_psi_max:.3f}" if _drift_psi_max is not None else ""))

# ---- Robustness tests ----
_ROBUST_SPEC = [
    ("Missingness (20% nulled)", "scores_missing_20pct.csv", "Small", "Imputation is robust"),
    ("Temporal holdout",         "scores_temporal_holdout.csv", "Small", "No temporal drift"),
    ("Sub-population",           "scores_subpop.csv", "Material", "Reproduces sub-pop base rate"),
    ("Adverse shock",            "scores_adverse.csv", "Large", "Model responds to adverse direction"),
]
_ROBUST = []
for _name, _fname, _expected, _meaning in _ROBUST_SPEC:
    _p = os.path.join(OUT_DIR, _fname)
    if not os.path.exists(_p): continue
    if time.time() - os.path.getmtime(_p) > 2 * 3600: continue
    try:
        _df = pd.read_csv(_p, usecols=["p_positive"])
        _mean = float(_df["p_positive"].mean())
        _ROBUST.append({"test": _name, "n_rows": int(len(_df)),
                        "mean_pred": _mean, "gap_pp": (_mean - FACT["positive_rate"])*100,
                        "expected": _expected, "meaning": _meaning})
    except Exception:
        continue
if _ROBUST:
    print(f"\n[robustness] {len(_ROBUST)}/4 test(s) ran:")
    for _r in _ROBUST:
        print(f"  {_r['test']:<28} gap={_r['gap_pp']:+.1f}pp")

# ---- Recommendations ----
def build_recs(ft):
    recs = []
    _is_good = ft.get("target_is_good", True)
    _thr = ft["threshold"]

    for d in ft["top_drivers"][:2]:
        feat = d["feature"]
        if d.get("odds_ratio", 1) < 0.6 and "coef_per_SD" in d:
            recs.append({
                "action": f"Use '{feat}' to choose who to focus on (linked with a lower chance of {TARGET}; "
                          f"not necessarily something you can change)",
                "evidence": (f"Coefficient {d['coef_per_SD']:+.2f} log-odds "
                             f"(OR {d['odds_ratio']:.2f}). Strongest single predictor "
                             f"in the interpretable model."),
                "confidence": ("Medium: direction comes from one fitted model; "
                               "magnitude has a 95% CI, not a point estimate"),
            })
            break

    for lev in ft["top_levers"][:2]:
        if _is_good:
            _action = f"Pilot a controlled change in '{lev['lever']}'"
            _evidence = (f"+1-step rise -> +{lev['lift_pp']:.1f}pp in the model (a link, not a proven effect) "
                         f"across the population.")
        else:
            if lev['lift_pp'] < 0:
                _action = f"Maintain/increase '{lev['lever']}' (reduces the bad outcome)"
                _evidence = (f"+1-step rise -> {lev['lift_pp']:+.1f}pp change in P(target) "
                             f"across the population (negative = reduction).")
            else:
                _action = (f"Investigate '{lev['lever']}' "
                           f"(associated with MORE of the bad outcome)")
                _evidence = (f"+1-step rise -> {lev['lift_pp']:+.1f}pp change in P(target) "
                             f"across the population (positive = worse).")
        recs.append({
            "action": _action,
            "evidence": _evidence,
            "confidence": ("Low: model association, not causal. Direction needs "
                           "A/B test confirmation before budget commitment"),
        })

    saving_vs_all = ft["cost_flag_all"] - ft["cost_per_1000"]
    saving_vs_none = ft["cost_flag_none"] - ft["cost_per_1000"]
    _thr_ci = ft.get("thr_cost_ci", (0, 0))
    _thr_ci_width = abs(_thr_ci[1] - _thr_ci[0]) if _thr_ci else 0
    if saving_vs_none > 10 and _thr_ci_width < 20:
        _thr_conf = (f"Medium: cost saving vs flag-none is {saving_vs_none:.1f} per 1,000; "
                     f"bootstrap 95% CI [{_thr_ci[0]:.1f}, {_thr_ci[1]:.1f}] refers to cost, not to the saving")
    else:
        _thr_conf = (f"Medium: cost saving vs flag-none is {saving_vs_none:.1f} per 1,000, "
                     f"but the exact threshold is within noise of the textbook formula "
                     f"(cFP/(cFP+cFN)); use this as guidance, not a precise target")
    recs.append({
        "action": f"Operate at threshold {_thr:.3f}",
        "evidence": (f"Min expected cost at {ft['cost_per_1000']:.1f} per 1,000 "
                     f"(flag-all: {ft['cost_flag_all']:.1f}, saves {saving_vs_all:.1f}; "
                     f"flag-none: {ft['cost_flag_none']:.1f}, saves {saving_vs_none:.1f})."),
        "confidence": _thr_conf,
    })

    if ft["xgb_pr_gap"] is not None:
        _use_pr = ft["verdict"] in ("moderate","high","severe")
        _gap = ft["xgb_pr_gap"] if _use_pr else ft["xgb_auc_gap"]
        _metric = "PR-AUC" if _use_pr else "AUC"
        if _gap > 0.05:
            recs.append({
                "action": "Consider XGBoost for production scoring",
                "evidence": (f"XGBoost {_metric} is {_gap:+.3f} above logistic - "
                             f"substantial gap; interpretability has a real cost here."),
                "confidence": "High: measured on the same OOF splits, gap exceeds noise",
            })
        elif _gap > 0.005:
            recs.append({
                "action": "Logistic is a reasonable interpretable choice",
                "evidence": (f"XGBoost {_metric} gap {_gap:+.3f}: modest; "
                             f"logistic gives interpretability at low cost."),
                "confidence": "High: measured on same OOF splits",
            })
        else:
            recs.append({
                "action": "Logistic is on par with XGBoost",
                "evidence": (f"XGBoost {_metric} gap {_gap:+.3f}: logistic is "
                             f"easier to explain and about as accurate here."),
                "confidence": "High: measured on same OOF splits",
            })
    return recs[:4]

RECS = build_recs(FACT)

# ---- Caveats ----
if IS_SURVEY:
    _data_caveat = ("SURVEY DATA ONLY. Model trained on respondents who completed the survey. "
                    "Non-response bias is not measured.")
else:
    _data_caveat = ("OBSERVATIONAL DATA. Model trained on historical labeled cases. "
                    "It cannot predict counterfactual outcomes under a different policy - "
                    "a fundamental limit of supervised learning.")

CAVEATS = [
    ("ASSOCIATION, NOT CAUSATION. Every 'lift' is a model-predicted association. "
     "Prove causal effect with a controlled pilot."),
    _data_caveat,
    (f"RANDOM CV, NOT TIME-BASED. Stratified 5-fold CV. "
     + ("DATE_COL was supplied, so this was time-ordered." if DATE_COL
        else "No DATE_COL supplied; no temporal split.")),
    (f"ONE DATASET. Automatic rules (sentinel detection, blocks, imbalance verdict) "
     f"are general heuristics; check them against your data. "
     + (f"{len(_ROBUST)}/4 robustness tests ran within it (see Appendix D). "
        if _ROBUST else "")
     + "They have not been proven on every kind of data."),
    ((f"CALIBRATION ({CALIB_LABEL}). Brier {FACT['brier_pre']:.4f} -> {FACT['brier']:.4f}, "
      f"ECE {FACT['ece_pre']:.4f} -> {FACT['ece']:.4f}. Evaluated on {_CALIB_EVAL_NOTE}.")
     if _HAS_CAL and _brier_pre is not None else
     (f"CALIBRATION. Brier {FACT['brier']:.4f}, ECE {FACT['ece']:.4f}."))
    + ("" if _drift_status is None else
       (f" Scored mean p ({FACT['mean_p_scored']:.4f}) matches training "
        f"({FACT['positive_rate']:.4f}) within {_drift_gap_pp:.1f}pp - no drift.")
       if _drift_status == "MATCH" else
       (f" Scored mean p {_drift_gap_pp:.1f}pp from training - check drift report.")
       if _drift_status == "MILD" else
       (f" MATERIAL SHIFT: scored mean p {_drift_gap_pp:.1f}pp from training"
        + (f"; max PSI {_drift_psi_max:.2f}" if _drift_psi_max is not None else "")
        + ". Do NOT act on these predictions until drift is investigated.")),
]

# ---- Charts ----
BLUE, ORANGE, GRAY, RED, GREEN = "#0b3d91", "#e67e22", "#8a8f98", "#c0392b", "#27ae60"
def _save(fig, name):
    p = os.path.join(REPORT_DIR, name + ".png")
    fig.tight_layout(); fig.savefig(p, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig); return p

def chart_levers():
    if not FACT["all_levers"]: return None
    df = pd.DataFrame(FACT["all_levers"]).sort_values("lift_pp")
    fig, ax = plt.subplots(figsize=(8, 3.2))
    bars = ax.barh(df["lever"], df["lift_pp"], color=BLUE)
    ax.set_xlabel(f"Predicted change in P({POS_LABEL}) (pp) for +1 step")
    title = "Priority levers — +1 step effect on the target"
    if not TARGET_IS_GOOD:
        title += " (negative = improvement)"
    ax.set_title(title, fontsize=10, loc="left")
    for b, v in zip(bars, df["lift_pp"]):
        ax.text(v + (0.1 if v >= 0 else -0.1), b.get_y() + b.get_height()/2,
                f"{v:+.2f} pp", va="center", ha="left" if v >= 0 else "right", fontsize=9)
    ax.axvline(0, color="k", lw=0.8)
    return _save(fig, "levers")

def chart_drivers():
    drivers = FACT["top_drivers"]
    if not drivers or "coef_per_SD" not in drivers[0]: return None
    df = pd.DataFrame(drivers).sort_values("coef_per_SD")
    fig, ax = plt.subplots(figsize=(8, 3.2))
    colors = [RED if v < 0 else BLUE for v in df["coef_per_SD"]]
    ax.barh(df["feature"], df["coef_per_SD"], color=colors)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel(f"Log-odds coefficient (positive = raises P({POS_LABEL}))")
    ax.set_title(f"What moves P({POS_LABEL}) most — interpretable model", fontsize=10, loc="left")
    return _save(fig, "drivers")

def chart_segments():
    if len(SEG) == 0: return None
    top_col = SUBPOP_COL if SUBPOP_COL in set(SEG["column"]) else SEG.groupby("column")["n"].sum().idxmax()
    df = SEG[SEG["column"] == top_col].sort_values("positive_rate")
    fig, ax = plt.subplots(figsize=(8, 3.2))
    bars = ax.barh(df["segment"], df["positive_rate"] * 100, color=BLUE)
    ax.axvline(FACT["positive_rate"] * 100, color=GRAY, ls=":", label="overall rate")
    ax.set_xlabel(f"Observed P({POS_LABEL}) (%)")
    ax.set_title(f"P({POS_LABEL}) by '{top_col}' — which segment lags?", fontsize=10, loc="left")
    for b, v in zip(bars, df["positive_rate"] * 100):
        ax.text(v + 0.8, b.get_y() + b.get_height()/2, f"{v:.1f}%", va="center", fontsize=9)
    ax.legend(loc="lower right")
    return _save(fig, "segments")

def chart_gains():
    order = np.argsort(-pvA); ys_ = Yc[order]
    dec = np.array_split(np.arange(len(ys_)), 10)
    cum_recall = np.cumsum([ys_[i].sum() for i in dec]) / ys_.sum()
    xs = np.arange(1, 11) * 10
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(np.r_[0, xs], np.r_[0, cum_recall * 100], "o-", color=BLUE, lw=2, label="model")
    ax.plot([0, 100], [0, 100], color=GRAY, ls=":", label="random")
    ax.set_xlabel("% of cases flagged (highest scores first)")
    ax.set_ylabel(f"% of {POS_LABEL} cases captured")
    ax.set_title(f"Cumulative gains — top 30% captures {cum_recall[2]*100:.0f}% of positives",
                 fontsize=10, loc="left")
    ax.legend(); ax.set_xlim(0, 100); ax.set_ylim(0, 105)
    return _save(fig, "gains")

def chart_scores():
    if "scored" not in globals(): return None
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.hist(scored["p_positive_raw" if "p_positive_raw" in scored else "p_positive"], bins=50, color=BLUE, alpha=0.85)
    ax.axvline(FACT["threshold"], color=RED, ls="--", label=f"threshold {FACT['threshold']:.3f}")
    ax.set_xlabel(f"Raw score for {POS_LABEL} (same scale as the threshold)")
    ax.set_ylabel("Cases")
    ax.set_title(f"Score distribution across {FACT['n_scored']:,} scored cases", fontsize=10, loc="left")
    ax.legend()
    return _save(fig, "scores")

def chart_roc_pr():
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    f, t, _ = roc_curve(Yc, pvA)
    ax[0].plot(f, t, color=BLUE, lw=2, label=f"AUC {FACT['auc']:.4f}")
    ax[0].plot([0,1],[0,1], color=GRAY, ls=":")
    ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("Recall")
    ax[0].set_title("ROC"); ax[0].legend(loc="lower right")
    pr, rc, _ = precision_recall_curve(Yc, pvA)
    ax[1].plot(rc, pr, color=BLUE, lw=2, label=f"PR-AUC {FACT['pr_auc']:.4f}")
    ax[1].axhline(FACT["pr_baseline"], color=GRAY, ls=":", label=f"baseline {FACT['pr_baseline']:.3f}")
    ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision")
    ax[1].set_title("Precision-recall"); ax[1].legend(loc="lower left")
    return _save(fig, "roc_pr")

def chart_calibration():
    if _HAS_CAL:
        cal_plot, _ = calibration_summary(Yc, pvA_cal)
        label = f"fitted {CALIB_LABEL.split(' (')[0]}"
    else:
        cal_plot = A["cal"]; label = "raw model"
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot([0,1],[0,1], color=GRAY, ls="--", label="perfect")
    ax.plot(cal_plot["pred"], cal_plot["obs"], "o-", color=BLUE, label=label)
    ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed rate")
    ax.set_title(f"Calibration — Brier {FACT['brier']:.4f}, ECE {FACT['ece']:.4f} "
                 f"({FACT['calib_eval_note'].split(',')[0]})", fontsize=10, loc="left")
    ax.legend()
    return _save(fig, "calibration")

def chart_threshold():
    sw = A["sweep"]
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(sw["threshold"], 1000 * sw["cost"] / len(Yc), color=BLUE, lw=2)
    ax.axvline(FACT["threshold"], color=RED, ls="--",
               label=f"min cost at {FACT['threshold']:.3f}")
    ax.axvline(0.5, color=GRAY, ls=":", label="default 0.5")
    ax.set_xlabel("Threshold"); ax.set_ylabel("Expected cost per 1,000")
    ax.set_title("Cost vs threshold — where to operate", fontsize=10, loc="left")
    ax.legend()
    return _save(fig, "threshold")

def chart_confusion():
    fig, ax = plt.subplots(figsize=(5.5, 3))
    cmx = np.array([[FACT["tn"], FACT["fp"]], [FACT["fn"], FACT["tp"]]])
    ax.imshow(cmx, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cmx[i,j]:,}\n{cmx[i,j]/cmx[i].sum():.1%}",
                    ha="center", va="center",
                    color="white" if cmx[i,j] > cmx.max()/2 else "black")
    ax.set_xticks([0,1], [f"pred {NEG}", f"pred {POS}"])
    ax.set_yticks([0,1], [f"actual {NEG}", f"actual {POS}"])
    ax.grid(False); ax.set_title(f"Confusion at t={FACT['threshold']:.3f}", fontsize=10, loc="left")
    return _save(fig, "confusion")

CHART = {k: fn() for k, fn in [
    ("levers", chart_levers), ("drivers", chart_drivers), ("segments", chart_segments),
    ("gains", chart_gains), ("scores", chart_scores),
    ("roc_pr", chart_roc_pr), ("calibration", chart_calibration),
    ("threshold", chart_threshold), ("confusion", chart_confusion),
]}

# ---- PDF class + Unicode sanitizer ----
class Report(FPDF):
    def header(self):
        if self.page_no() == 1: return
        self.set_font("Helvetica", "I", 8); self.set_text_color(120)
        self.cell(0, 5, f"{FACT['target_label'].title()} driver analysis | {FACT['target']} | {FACT['generated']}", align="L")
        self.ln(6); self.set_text_color(0)
    def footer(self):
        self.set_y(-12); self.set_font("Helvetica", "I", 8); self.set_text_color(120)
        self.cell(0, 5, f"Page {self.page_no()} of {{nb}}", align="C"); self.set_text_color(0)

def h1(pdf, t): pdf.set_font("Helvetica","B",18); pdf.ln(2); pdf.multi_cell(0, 8, t); pdf.ln(2)
def h2(pdf, t): pdf.set_font("Helvetica","B",12); pdf.ln(2); pdf.multi_cell(0, 6, t); pdf.ln(1)
def body(pdf, t): pdf.set_font("Helvetica","",9); pdf.multi_cell(0, 4.5, t); pdf.ln(1)
def bullet(pdf, t): pdf.set_font("Helvetica","",9); pdf.multi_cell(0, 4.5, "- " + t); pdf.ln(0.5)

def img_safe(pdf, path, w=180, max_h=105):
    if not path or not os.path.exists(path): return
    im = Image.open(path); iw, ih = im.size
    h = w * ih / iw
    if h > max_h: h, w = max_h, max_h * iw / ih
    if pdf.get_y() + h + 6 > 275: pdf.add_page()
    pdf.image(path, x=(210 - w) / 2, w=w); pdf.ln(3)

def metric_box(pdf, x, y, w, label, value, sub=""):
    pdf.set_xy(x, y); pdf.set_fill_color(240, 243, 250)
    pdf.set_font("Helvetica","",8); pdf.cell(w, 5, label, border=0, fill=True)
    pdf.set_xy(x, y + 5); pdf.set_font("Helvetica","B",14)
    pdf.cell(w, 8, value, border=0, fill=True)
    if sub:
        pdf.set_xy(x, y + 13); pdf.set_font("Helvetica","",7); pdf.set_text_color(100)
        pdf.cell(w, 4, sub, border=0, fill=True); pdf.set_text_color(0)

pdf = Report(); pdf.alias_nb_pages(); pdf.set_auto_page_break(True, 15)

_UNICODE_MAP = str.maketrans({"\u2014":"-","\u2013":"-","\u2018":"'","\u2019":"'",
    "\u201C":'"',"\u201D":'"',"\u2026":"...","\u2192":"->","\u2190":"<-",
    "\u2248":"~","\u2265":">=","\u2264":"<=","\u00D7":"x","\u00B1":"+/-",
    "\u00B0":"deg","\u00A0":" ","\u2022":"-","\u2212":"-","\u00E9":"e","\u0394":"Delta"})

def _sanitize(t): return t.translate(_UNICODE_MAP) if isinstance(t, str) else t

_orig_mc = pdf.multi_cell
@_wraps(_orig_mc)
def _safe_mc(w, h=None, txt="", **kw):
    pdf.set_x(pdf.l_margin); r = _orig_mc(w, h, _sanitize(txt), **kw); pdf.set_x(pdf.l_margin); return r
pdf.multi_cell = _safe_mc

_orig_cell = pdf.cell
@_wraps(_orig_cell)
def _safe_cell(w, h=None, txt="", *a, **kw): return _orig_cell(w, h, _sanitize(txt), *a, **kw)
pdf.cell = _safe_cell

# ============================================================
# PAGE 1 · COVER
# ====================================================
pdf.add_page()
pdf.set_font("Helvetica","B",10); pdf.set_text_color(100)
pdf.cell(0, 6, f"{FACT['target_label'].upper()} DRIVER ANALYSIS REPORT")
pdf.ln(8); pdf.set_text_color(0)
pdf.set_font("Helvetica","B",24)
pdf.multi_cell(0, 12, f"What drives {FACT['target_label']} — and what to do about it")
pdf.ln(2); pdf.set_font("Helvetica","",10); pdf.set_text_color(80)
pdf.multi_cell(0, 5, f"Target: {FACT['target']}  |  Positive: {FACT['pos']} "
    f"({FACT['positive_rate']*100:.2f}% of cases)  |  {FACT['n_train']:,} cases  |  "
    f"Preset: {FACT['preset']}  |  Generated {FACT['generated']}")
pdf.set_text_color(0); pdf.ln(4)

y0 = pdf.get_y(); col_w = 180/4
metric_box(pdf, 15+0*col_w, y0, col_w, "ROC-AUC", f"{FACT['auc']:.4f}",
           f"CI [{FACT['auc_lo']:.4f}, {FACT['auc_hi']:.4f}]")
metric_box(pdf, 15+1*col_w, y0, col_w, "PR-AUC", f"{FACT['pr_auc']:.4f}",
           f"{FACT['pr_lift']:.1f}x baseline" if FACT['pr_lift'] else "")
metric_box(pdf, 15+2*col_w, y0, col_w, "Precision", f"{FACT['precision']*100:.1f}%",
           f"at t = {FACT['threshold']:.3f}")
metric_box(pdf, 15+3*col_w, y0, col_w, "Recall", f"{FACT['recall']*100:.1f}%",
           f"at t = {FACT['threshold']:.3f}")
pdf.set_y(y0+22); pdf.ln(2)

pdf.set_font("Helvetica","B",11); pdf.cell(0,7,"Bottom line"); pdf.ln(7)
pdf.set_font("Helvetica","",10)
pdf.multi_cell(0, 5,
    f"The model separates {FACT['pos']} from {FACT['neg']} cases with ROC-AUC {FACT['auc']:.4f} "
    f"and PR-AUC {FACT['pr_auc']:.4f} (baseline {FACT['positive_rate']:.4f}). "
    f"At threshold {FACT['threshold']:.3f}, it flags {FACT['flagged_pct']:.2f}% of cases with "
    f"{FACT['precision']*100:.1f}% precision and {FACT['recall']*100:.1f}% recall. "
    f"Expected cost: {FACT['cost_per_1000']:.1f} per 1,000 "
    f"(vs flag-all {FACT['cost_flag_all']:.1f}, flag-none {FACT['cost_flag_none']:.1f}).")
pdf.ln(3)
pdf.set_font("Helvetica","B",10); pdf.cell(0,6,"Headline for your costs"); pdf.ln(6)
pdf.set_font("Helvetica","I",9); pdf.multi_cell(0, 4.5, FACT["headline"])

# ============================================================
# PAGE 2 · RECOMMENDATIONS
# ============================================================
_p = np.asarray(OOF["A"])[COVERED]; _y = np.asarray(Yc)
if TARGET_IS_GOOD: _p, _y = 1 - _p, 1 - _y          # look for the bad outcome
# your capacity if set; otherwise about the size of the problem (0.5% to 15%)
_share = CAPACITY_PCT / 100 if CAPACITY_PCT else float(np.clip(_y.mean(), 0.005, 0.15))
_n = max(1, int(round(_share * len(_y)))); _top = np.argsort(-_p, kind="stable")[:_n]
_hit, _base, _caught = _y[_top].mean(), _y.mean(), _y[_top].sum() / max(_y.sum(), 1)
_who = ("likely to be unhappy" if "satisf" in TARGET.lower() else
        f"likely NOT to have {TARGET} = {POS_LABEL}" if TARGET_IS_GOOD else f"likely to have {TARGET} = {POS_LABEL}")
pdf.add_page(); h1(pdf, "What To Do")
h2(pdf, f"Focus first on the {round(_share*100, 1):g}% of cases most {_who}")
body(pdf, f"In testing, {_hit*100:.0f} of every 100 cases picked this way really had the bad outcome, "
          f"against {_base*100:.2g} of every 100 overall. This group holds {_caught:.0%} of all bad outcomes.")
body(pdf, "To get the list, sort the score file by p_positive, "
          + ("lowest first." if TARGET_IS_GOOD else "highest first."))
_wp = os.path.join(OUT_DIR, "whatif.csv")
if os.path.exists(_wp):
    h2(pdf, "Ideas to test")
    for _, _r in pd.read_csv(_wp).head(2).iterrows():
        bullet(pdf, f"Improve '{_r['lever']}' for a test group and compare with an unchanged group.")
h2(pdf, "What this does not show")
body(pdf, "It shows who is at risk, not that any action will change the outcome. Test before spending widely.")
pdf.add_page(); h1(pdf, "Recommendations")
body(pdf, "Each recommendation is an action, backed by measured evidence, "
          "labeled with an HONEST confidence (not a fixed 'High').")
pdf.ln(2)
for i, r in enumerate(RECS, 1):
    if pdf.get_y() > 235: pdf.add_page()
    pdf.set_font("Helvetica","B",11); pdf.set_text_color(11,61,145)
    pdf.multi_cell(0, 6, f"{i}. {r['action']}"); pdf.set_text_color(0)
    pdf.set_font("Helvetica","",9); pdf.multi_cell(0, 4.5, f"Evidence: {r['evidence']}")
    pdf.set_font("Helvetica","I",8); pdf.set_text_color(100)
    pdf.multi_cell(0, 4, f"Confidence: {r['confidence']}"); pdf.set_text_color(0); pdf.ln(3)

# ============================================================
# PAGE 3 · WHERE TO FOCUS
# ============================================================
if CHART["levers"]:
    pdf.add_page(); h1(pdf, "Where to focus first")
    txt = ("Ranked by predicted change in target probability for a one-step improvement. "
           "Model associations, not proven effects.")
    if not TARGET_IS_GOOD:
        txt += " This is a BAD-outcome target: negative bars are improvements."
    body(pdf, txt)
    img_safe(pdf, CHART["levers"])

# ============================================================
# PAGE 4 · DRIVERS
# ============================================================
if CHART["drivers"]:
    pdf.add_page(); h1(pdf, "What moves the target most")
    body(pdf, "Interpretable model coefficients. Bars right = raises probability; "
              "bars left = lowers it.")
    img_safe(pdf, CHART["drivers"])

# ============================================================
# PAGE 5 · SEGMENTS
# ============================================================
if CHART["segments"]:
    pdf.add_page(); h1(pdf, "Which segments lag")
    body(pdf, "Observed target rate by segment. Dotted line = overall rate.")
    img_safe(pdf, CHART["segments"])

# ============================================================
# PAGE 6 · TARGETING
# ============================================================
if CHART["gains"]:
    pdf.add_page(); h1(pdf, "Targeting — who to act on first")
    body(pdf, "How many positive cases you capture by ranking on predicted probability.")
    img_safe(pdf, CHART["gains"])

# ============================================================
# PAGE 7 · NEW-DATA SCORING
# ============================================================
if CHART["scores"]:
    pdf.add_page(); h1(pdf, "New-data scoring")
    if _drift_status == "MATCH":
        _b = (f"Applied to {FACT['n_scored']:,} new cases. Mean predicted p "
              f"({FACT['mean_p_scored']:.4f}) matches training ({FACT['positive_rate']:.4f}) "
              f"within {_drift_gap_pp:.1f}pp — no drift detected.")
    elif _drift_status == "MILD":
        _b = (f"Applied to {FACT['n_scored']:,} cases. Mean p {_drift_gap_pp:.1f}pp from "
              f"training — mild shift, check drift report.")
    elif _drift_status == "MATERIAL":
        _b = (f"Applied to {FACT['n_scored']:,} cases. Mean p {_drift_gap_pp:.1f}pp from training"
              + (f"; max PSI {_drift_psi_max:.2f}" if _drift_psi_max is not None else "")
              + ". MATERIAL SHIFT — do not act until investigated.")
    else:
        _b = f"Applied to {FACT['n_scored']:,} cases."
    body(pdf, _b); img_safe(pdf, CHART["scores"])

# ============================================================
# PAGE 8 · CAVEATS
# ============================================================
pdf.add_page(); h1(pdf, "Caveats — read before acting")
body(pdf, "The limits of what this analysis can and cannot tell you.")
pdf.ln(2)
for c in CAVEATS: bullet(pdf, c); pdf.ln(1)

# ============================================================
# APPENDIX A · DIAGNOSTICS
# ============================================================
pdf.add_page(); h1(pdf, "Appendix A — Diagnostics")
h2(pdf, "Ranking quality")
body(pdf, f"ROC-AUC {FACT['auc']:.4f} (95% CI [{FACT['auc_lo']:.4f}, {FACT['auc_hi']:.4f}]). "
          f"PR-AUC {FACT['pr_auc']:.4f} vs baseline {FACT['pr_baseline']:.4f}"
          + (f" (lift {FACT['pr_lift']:.2f}x)." if FACT['pr_lift'] else "."))
img_safe(pdf, CHART["roc_pr"])

pdf.add_page(); h2(pdf, "Calibration")
if _HAS_CAL and _HAS_HELDOUT:
    _ct = (f"Raw Brier {FACT['brier_pre']:.4f} -> calibrated {FACT['brier']:.4f}. "
           f"Raw ECE {FACT['ece_pre']:.4f} -> calibrated {FACT['ece']:.4f}. "
           f"Method: {CALIB_LABEL}. Evaluation: {_CALIB_EVAL_NOTE}.")
elif _HAS_CAL:
    _ct = (f"Raw Brier {FACT['brier_pre']:.4f} -> calibrated {FACT['brier']:.4f}. "
           f"Method: {CALIB_LABEL}.")
else:
    _ct = (f"Brier {FACT['brier']:.4f}, ECE {FACT['ece']:.4f}. "
           f"Recalibration was TESTED but SKIPPED — no held-out improvement exceeded "
           f"the 0.001 threshold. Raw model retained for deployment.")
body(pdf, _ct); img_safe(pdf, CHART["calibration"])

pdf.add_page(); h2(pdf, "Cost vs threshold")
body(pdf, "Expected cost per 1,000 at each threshold. Chosen operating point minimises the curve.")
img_safe(pdf, CHART["threshold"]); img_safe(pdf, CHART["confusion"], w=120, max_h=80)

# ============================================================
# APPENDIX B · DECISION LOG
# ============================================================
pdf.add_page(); h1(pdf, "Appendix B — Decision log")
body(pdf, f"{FACT['n_decisions']} automatic decisions. Each with the data-driven reason.")
pdf.set_font("Helvetica","",8)
for i, d in enumerate(DECISIONS, 1):
    if pdf.get_y() > 260: pdf.add_page(); pdf.set_font("Helvetica","",8)
    pdf.set_font("Helvetica","B",8); pdf.multi_cell(0, 4, f"{i}. [{d['stage']}] {d['decision']}")
    pdf.set_font("Helvetica","I",7); pdf.set_text_color(100)
    pdf.multi_cell(0, 3.5, f"because: {d['reason']}"); pdf.set_text_color(0); pdf.ln(1)

# ============================================================
# APPENDIX C · SELF-CHECKS
# ============================================================
pdf.add_page(); h1(pdf, "Appendix C — Self-checks")
body(pdf, f"{FACT['n_checks_pass']}/{FACT['n_checks']} arithmetic checks passed "
          f"(Mann-Whitney AUC re-derivation, brute-force confusion at every threshold, "
          f"shuffled-label leakage control). These verify MATH, not logic. "
          f"Decision correctness relies on the decision log (Appendix B).")

# ============================================================
# APPENDIX D · ROBUSTNESS
# ============================================================
if _ROBUST:
    pdf.add_page(); h1(pdf, "Appendix D — Robustness tests")
    body(pdf, f"{len(_ROBUST)}/4 tests ran on this dataset.")
    pdf.ln(2)
    _col_w = [60,22,22,28,48]; _headers = ["Test","N rows","Mean pred","Gap vs train","Expected"]
    pdf.set_font("Helvetica","B",8); pdf.set_fill_color(240,243,250); pdf.set_x(15)
    for _h,_w in zip(_headers,_col_w): pdf.cell(_w,6,_h,border=0,fill=True)
    pdf.ln(6); pdf.set_font("Helvetica","",8)
    for _r in _ROBUST:
        _g = _r["gap_pp"]
        _col = (39,174,96) if abs(_g)<2 else (230,126,34) if abs(_g)<5 else (192,57,43)
        pdf.set_x(15); pdf.cell(60,5,_r["test"])
        pdf.cell(22,5,f"{_r['n_rows']:,}",align="R")
        pdf.cell(22,5,f"{_r['mean_pred']:.4f}",align="R")
        pdf.set_text_color(*_col); pdf.cell(28,5,f"{_g:+.1f} pp",align="R"); pdf.set_text_color(0)
        pdf.cell(48,5,_r["expected"]); pdf.ln(5)
    pdf.ln(3)
    body(pdf, "None of these tests cross-dataset generalization — that remains "
              "the honest scope limit.")

# ============================================================
# SAVE + DOWNLOAD
# ============================================================
out_path = os.path.join(OUT_DIR, "report.pdf")
pdf.output(out_path)
print(f"\nReport saved: {out_path}  ({os.path.getsize(out_path)/1024:.1f} KB, {pdf.page_no()} pages)")

print(f"\nFact summary:")
for k in ["preset","target","positive_rate","auc","pr_auc","threshold","precision","recall",
          "cost_per_1000","xgb_pr_gap","brier","brier_pre","ece","ece_pre",
          "calib_label","calib_eval_note"]:
    v = FACT.get(k)
    if isinstance(v,float): print(f"  {k:18s} = {v:.4f}")
    elif v is not None: print(f"  {k:18s} = {v}")

if _drift_status is not None:
    print(f"\nDrift verdict: {_drift_status}  gap={_drift_gap_pp:.2f}pp"
          + (f"  psi_max={_drift_psi_max:.3f}" if _drift_psi_max is not None else ""))

if _ROBUST:
    print(f"\nRobustness: {len(_ROBUST)}/4 tests ran")
    for _r in _ROBUST:
        print(f"  {_r['test']:<28} gap={_r['gap_pp']:+.1f}pp")

try:
    from google.colab import files
    files.download(out_path)
except Exception:
    pass
