# @title Cell 2 · PIPELINE — frozen, reads CONFIG from Cell 1
# =============================================================================
# This cell does NOT define CONFIG. It requires Cell 1 to have run first.
# Fixes applied:
#   [1] Sentinel zeros: cross-validated accept/reject (not a fixed guard)
#   [2] DATE_COL dtype guard: disables temporal CV if column is not datetime
#   [3] GROUP_COL <2 groups: falls back to stratified CV (no crash)
#   [4] Calibration: HELD-OUT evaluation (no same-data leak)
#   [5] Drift: calibrated vs calibrated (no false PSI alarm)
#   [6] Numeric parse: object columns that are ≥95% numeric get parsed
#   [7] VIF: drop identical columns (|corr|>0.999) before standard VIF
#   [8] Capacity: warn when cost-optimal threshold conflicts with CAPACITY_PCT
#   [9] Calibration gate: skip recalibration if Brier improvement < 0.001
#  [10] Lever polarity: TARGET_IS_GOOD flips what "reliable" means
#  [11] CONFIG_ECHO includes TARGET_IS_GOOD (for downstream)
# =============================================================================

# =============================================================================
# 0 · GUARD — verify Cell 1 loaded
# =============================================================================
_REQUIRED = [
    "PRESET","TARGET","POSITIVE_VALUE","NEGATIVE_VALUE","TARGET_IS_GOOD",
    "COST_FP","COST_FN",
    "CAPACITY_PCT","ID_COLS","DROP_COLS","DATE_COL","GROUP_COL",
    "SENTINEL_POLICY","MAX_MISSING_FRAC","ADD_BLOCK_AGGREGATES","MODEL_B_STYLE",
    "MAX_ROWS","N_FOLDS","RANDOM_STATE","TUNE_C","VIF_MAX",
    "RUN_WHATIF","RUN_XGB_BENCHMARK","RECALIBRATE","CALIB_METHOD","PSI_WARN",
    "SUBPOP_COL","SUBPOP_VAL","ADVERSE_COL","ADVERSE_DIR",
    "DATA_PATH","SCORE_PATH","OUT_DIR","LEVER_META",
]
_missing = [k for k in _REQUIRED if k not in globals()]
if _missing:
    raise RuntimeError(
        f"Cell 1 CONFIG not loaded — missing globals: {_missing}\n"
        f"Run Cell 1 (CONFIG) first, then re-run Cell 2."
    )

# =============================================================================
# 1 · SETUP
# =============================================================================
import os, io, json, math, time, warnings, pickle
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             log_loss, roc_curve, precision_recall_curve, confusion_matrix)
from sklearn.model_selection import (StratifiedKFold, GroupKFold, TimeSeriesSplit,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
try:
    import statsmodels.api as sm; HAS_SM = True
except Exception: HAS_SM = False
try:
    import xgboost as xgb; HAS_XGB = True
except Exception: HAS_XGB = False

plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False})

DECISIONS, WARNINGS = [], []
def decide(stage, decision, reason):
    DECISIONS.append({"stage": stage, "decision": decision, "reason": reason})
    print(f"[DECISION] {stage}: {decision}\n           why: {reason}")
def warn(msg):
    WARNINGS.append(msg); print(f"[WARNING] {msg}")

os.makedirs(OUT_DIR, exist_ok=True)
print(f"Setup OK · statsmodels: {HAS_SM} · xgboost: {HAS_XGB}")
print(f"Config from Cell 1: PRESET={PRESET}  TARGET={TARGET!r}  "
      f"TARGET_IS_GOOD={TARGET_IS_GOOD}  CALIB={CALIB_METHOD}  "
      f"COST_FN={COST_FN}  CAPACITY={CAPACITY_PCT}")

# =============================================================================
# 2 · LOAD INPUTS + TARGET ENCODING
# =============================================================================
def load_inputs():
    if DATA_PATH:
        train = pd.read_csv(DATA_PATH)
        scores = []
        if SCORE_PATH:
            scores.append((os.path.basename(SCORE_PATH), pd.read_csv(SCORE_PATH)))
        return train, scores
    try:
        from google.colab import files
        up = files.upload()
    except ImportError:
        raise ValueError("Set DATA_PATH (file upload only works in Colab).")
    if not up:
        raise ValueError("No files uploaded.")
    dfs = {n: pd.read_csv(io.BytesIO(b)) for n, b in up.items()}
    train_name = next((n for n, d in dfs.items() if TARGET in d.columns), None)
    if train_name is None:
        raise ValueError(f"None of {list(dfs)} has a '{TARGET}' column.")
    train = dfs.pop(train_name)
    print(f"Training file: {train_name}  ({train.shape[0]:,} × {train.shape[1]})")
    scores = []
    for n, d in dfs.items():
        print(f"Score-only file (no '{TARGET}'): {n}  ({d.shape[0]:,} × {d.shape[1]})")
        scores.append((n, d))
    return train, scores

def encode_target(s, positive_value=None, negative_value=None):
    vals = list(pd.unique(s.dropna()))
    if len(vals) == 2:
        norm = {v: str(v).strip().lower() for v in vals}
        if positive_value is not None:
            hits = [v for v in vals if norm[v] == str(positive_value).strip().lower()]
            if not hits:
                raise ValueError(f"POSITIVE_VALUE={positive_value!r} not in {vals}")
            pos, how = hits[0], "set by you"
        else:
            yes_like = {"1", "1.0", "true", "yes", "y", "t"}
            hits = [v for v in vals if norm[v] in yes_like]
            if len(hits) == 1:
                pos, how = hits[0], "auto: looks like a 'yes' flag"
            else:
                pos = s.value_counts().idxmin()
                how = "auto: MINORITY class (ambiguous)"
                warn(f"POSITIVE_VALUE not set, {vals} ambiguous -> minority {pos!r}. "
                     f"Set POSITIVE_VALUE to override.")
        pos = pos.item() if isinstance(pos, np.generic) else pos
        neg = [v for v in vals if v != pos][0]
        neg = neg.item() if isinstance(neg, np.generic) else neg
        y = pd.Series(np.where(s.isna(), np.nan, (s == pos).astype(float)), index=s.index)
        return y, pos, neg, how

    if positive_value is None or negative_value is None:
        raise ValueError(
            f"TARGET has {len(vals)} classes {vals}. For multi-class targets, set "
            f"POSITIVE_VALUE and NEGATIVE_VALUE in Cell 1 preset."
        )
    norm = {v: str(v).strip().lower() for v in vals}
    pos_hits = [v for v in vals if norm[v] == str(positive_value).strip().lower()]
    neg_hits = [v for v in vals if norm[v] == str(negative_value).strip().lower()]
    if not pos_hits or not neg_hits:
        raise ValueError(
            f"POSITIVE_VALUE={positive_value!r} or NEGATIVE_VALUE={negative_value!r} "
            f"not in {vals}"
        )
    pos, neg = pos_hits[0], neg_hits[0]
    kept = (s == pos) | (s == neg)
    dropped = s.notna() & ~kept
    if dropped.any():
        warn(f"{int(dropped.sum()):,} rows have other classes "
             f"({sorted(set(s[dropped]))}) — dropped.")
    y = pd.Series(np.nan, index=s.index)
    y[kept] = (s[kept] == pos).astype(float)
    return y, pos, neg, f"multi-class collapsed: positive={pos!r}, negative={neg!r}"

raw, SCORE_FILES = load_inputs()
print(f"Loaded: {raw.shape[0]:,} rows × {raw.shape[1]} columns")
if TARGET not in raw.columns:
    raise ValueError(f"TARGET '{TARGET}' not in columns: {list(raw.columns)}")

y_all, POS, NEG, how = encode_target(raw[TARGET], POSITIVE_VALUE, NEGATIVE_VALUE)
n_blank = int(y_all.isna().sum())
if n_blank: warn(f"{n_blank:,} rows have a blank or dropped target; removed.")
raw = raw.loc[y_all.notna()].copy(); y_all = y_all.loc[raw.index].astype(int)
decide("target", f"positive = {POS!r}  (negative = {NEG!r})", how)

# DATE_COL dtype guard
if DATE_COL and not pd.api.types.is_datetime64_any_dtype(raw[DATE_COL]):
    _s = raw[DATE_COL]
    _d = pd.to_datetime(_s, format="%b-%Y", errors="coerce")          # e.g. Dec-2015
    if _d.notna().mean() < 0.95 and not pd.api.types.is_numeric_dtype(_s):
        _d = pd.to_datetime(_s, format="mixed", errors="coerce")
    if _d.notna().mean() >= 0.95:
        raw[DATE_COL] = _d
if DATE_COL:
    if pd.api.types.is_datetime64_any_dtype(raw[DATE_COL]):
        order = raw[DATE_COL].argsort(kind="stable")
        raw = raw.iloc[order]; y_all = y_all.iloc[order]
    else:
        warn(f"DATE_COL='{DATE_COL}' is not datetime dtype "
             f"(got {raw[DATE_COL].dtype}). Alphabetical sort would be "
             f"meaningless — disabling temporal CV for this run.")
        DATE_COL = None

if MAX_ROWS and len(raw) > MAX_ROWS:
    if DATE_COL:
        keep_idx = np.sort(np.random.RandomState(RANDOM_STATE).choice(
            len(raw), MAX_ROWS, replace=False))
    else:
        keep_idx, _ = train_test_split(np.arange(len(raw)), train_size=MAX_ROWS,
                                       stratify=y_all.values, random_state=RANDOM_STATE)
        keep_idx = np.sort(keep_idx)
    raw = raw.iloc[keep_idx]; y_all = y_all.iloc[keep_idx]
    decide("sampling", f"{MAX_ROWS:,}-row stratified sample",
           "MAX_ROWS keeps run time small; set None to use all rows")
raw = raw.reset_index(drop=True); y = y_all.reset_index(drop=True).values.astype(int)
print(f"Working data: {len(y):,} rows | positives = {y.sum():,} ({y.mean():.1%}) "
      f"| negatives = {(1-y).sum():,}")

# =============================================================================
# 3 · EDA  (+ PATCH 2a: numeric parse of object columns)
# =============================================================================
MAX_LEVELS = 50
def col_kind(s, n):
    nun = s.nunique(dropna=True)
    if pd.api.types.is_datetime64_any_dtype(s): return "datetime", nun
    if nun <= 1: return "constant", nun
    if pd.api.types.is_bool_dtype(s): return "binary", nun
    if pd.api.types.is_numeric_dtype(s):
        if nun == 2: return "binary", nun
        is_int = np.all(np.mod(s.dropna().to_numpy(float), 1) == 0)
        if is_int and nun / n > 0.99: return "id_like", nun
        return ("ordinal" if (is_int and nun <= 11) else "numeric"), nun
    if nun / n > 0.95: return "id_like", nun
    if nun > MAX_LEVELS: return "high_cardinality", nun
    return ("binary" if nun == 2 else "categorical"), nun

def uni_auc(s, y):
    try:
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            v = s.fillna(s.median()).to_numpy(float)
        else:
            rate = pd.Series(y).groupby(s.astype(str).values).transform("mean").to_numpy()
            v = rate
        a = roc_auc_score(y, v); return max(a, 1 - a)
    except Exception:
        return np.nan

feat_df = raw.drop(columns=[TARGET])
PARSED_NUM = []

# PATCH 2a: convert object columns to numeric if ≥95% of non-null values parse.
# This catches things like Telco's TotalCharges (11 blank strings make the whole
# column object, but 99.85% of values are valid floats). Without this, they get
# dropped as "high_cardinality (>50 levels)" and a real numeric feature is lost.
for _c in list(feat_df.columns):
    if feat_df[_c].dtype == object:
        _num = pd.to_numeric(feat_df[_c], errors="coerce")
        _parseable_frac = float(_num.notna().mean())
        _original_n = int(feat_df[_c].notna().sum())
        _parseable_n = int(_num.notna().sum())
        if _parseable_frac >= 0.95 and _parseable_n >= 10:
            _n_unparseable = _original_n - _parseable_n
            feat_df[_c] = _num
            PARSED_NUM.append(_c)
            if _c in raw.columns:
                raw[_c] = _num  # keep raw in sync so apply_prep sees numeric
            decide("numeric-parse", f"'{_c}' converted object → numeric",
                   f"{_parseable_frac:.1%} of values parseable, "
                   f"{_n_unparseable} unparseable → NaN")

n = len(feat_df)
prof_rows = []
for c in feat_df.columns:
    kind, nun = col_kind(feat_df[c], n)
    miss = 100 * feat_df[c].isna().mean()
    if c in ID_COLS or kind == "id_like": action = "drop (id)"
    elif c in DROP_COLS: action = "drop (you)"
    elif c == GROUP_COL: action = "drop (group id)"
    elif c == DATE_COL: action = "drop (date)"
    elif kind == "constant": action = "drop (constant)"
    elif kind == "high_cardinality": action = f"drop (>{MAX_LEVELS} levels)"
    elif kind == "datetime": action = "drop (datetime)"
    elif miss / 100 > MAX_MISSING_FRAC: action = f"drop (>{MAX_MISSING_FRAC:.0%} missing)"
    else: action = "keep"
    prof_rows.append({"column": c, "kind": kind, "n_unique": nun,
                      "missing_%": round(miss, 2), "action": action})
prof = pd.DataFrame(prof_rows)

samp = np.random.RandomState(RANDOM_STATE).choice(n, min(n, 150_000), replace=False)
prof["uni_AUC"] = [round(uni_auc(feat_df[c].iloc[samp], y[samp]), 3) if a == "keep" else np.nan
                   for c, a in zip(prof["column"], prof["action"])]
print(prof.to_string(index=False))

for _, r in prof[prof["uni_AUC"] >= 0.98].iterrows():
    warn(f"'{r['column']}' alone gives AUC {r['uni_AUC']}. Possible LEAKAGE. "
         f"Likely populated only for positives — add to DROP_COLS.")
dups = int(feat_df.duplicated().sum())
if dups: warn(f"{dups:,} identical rows ({dups/n:.1%}). Can inflate CV scores.")

for _, r in prof[prof["action"].str.startswith("drop (") &
                 prof["missing_%"].gt(100 * MAX_MISSING_FRAC)].iterrows():
    decide("columns", f"drop '{r['column']}'",
           f"{r['missing_%']}% missing > {MAX_MISSING_FRAC:.0%} threshold")
for c in prof.loc[prof["action"] != "keep", "column"]:
    reason = prof.loc[prof["column"] == c, "action"].iloc[0]
    if not reason.startswith(f"drop (>{MAX_MISSING_FRAC:.0%} missing)"):
        decide("columns", f"ignore '{c}'", reason)

KEEP = prof.loc[prof["action"] == "keep", "column"].tolist()

# =============================================================================
# 4 · FEATURE ENGINEERING + IMBALANCE
# =============================================================================
def detect_sentinel_cols(df, cols):
    out = []
    for c in cols:
        s = df[c]
        if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s): continue
        v = s.dropna()
        if len(v) == 0: continue
        u = np.sort(v.unique())
        if not (3 <= len(u) <= 11) or not np.all(np.mod(u, 1) == 0): continue
        if not (u[0] == 0 and u[1] == 1): continue
        if (v == 0).sum() < 5: continue
        zr = (v == 0).mean()
        if zr > 0.30: continue
        out.append(c)
    return out

SENT_DETECTED = detect_sentinel_cols(feat_df, KEEP)

def detect_blocks(df, cols, sent_cols):
    tmp = df[cols].copy()
    for c in sent_cols: tmp[c] = tmp[c].where(tmp[c] != 0, np.nan)
    groups = {}
    for c in cols:
        s = tmp[c]
        if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s): continue
        v = s.dropna()
        if len(v) == 0 or not np.all(np.mod(v.to_numpy(float), 1) == 0): continue
        if 4 <= v.nunique() <= 11 and v.min() in (0, 1):
            groups.setdefault(v.max(), []).append(c)
    blocks = []
    for k, cs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        if len(cs) >= 4:
            mc = tmp[cs].sample(min(len(tmp), 50_000),
                                random_state=RANDOM_STATE).corr().to_numpy()
            mean_r = mc[np.triu_indices(len(cs), 1)].mean()
            if mean_r >= 0.05: blocks.append(cs)
    return blocks[:2]

MISS_FLAG = [c for c in KEEP if 0.02 <= feat_df[c].isna().mean() < 0.30]
if MISS_FLAG:
    decide("missing values", f"add 'was missing' flag for {MISS_FLAG}",
           "missingness ≥2% may carry signal; values median-imputed in-fold")

def apply_prep(df, KEEP_, MISS_FLAG_, SENT_COLS_, BLOCKS_, SENT_FLAGS_=None):
    missing = [c for c in KEEP_ if c not in df.columns]
    if missing:
        raise ValueError(f"Scoring data missing {len(missing)} required columns: "
                         f"{missing[:10]}" + ("..." if len(missing) > 10 else ""))
    X = df[KEEP_].copy()
    for c in X.columns:
        if pd.api.types.is_bool_dtype(X[c]): X[c] = X[c].astype(int)
    for c in MISS_FLAG_:
        X[c + "__missing"] = X[c].isna().astype(int)
    for c in SENT_COLS_:
        zero = (X[c] == 0)
        flag_name = c + "__notrated"
        create = zero.mean() >= 0.02 if SENT_FLAGS_ is None else (flag_name in SENT_FLAGS_)
        if create: X[flag_name] = zero.astype(int)
        X[c] = X[c].where(~zero, np.nan)
    for i, b in enumerate(BLOCKS_, 1):
        M = X[b].to_numpy(float)
        with np.errstate(all="ignore"):
            X[f"block{i}_mean"] = np.nanmean(M, axis=1)
            X[f"block{i}_min"]  = np.nanmin(M, axis=1)
            X[f"block{i}_std"]  = np.nanstd(M, axis=1)
    return X

def _sent_state(sent_cols):
    flags = [c + "__notrated" for c in sent_cols if (feat_df[c] == 0).mean() >= 0.02]
    blocks = detect_blocks(feat_df, KEEP, sent_cols) if ADD_BLOCK_AGGREGATES else []
    return flags, blocks

def _quick_logloss(sent_cols, idx):
    flags, blocks = _sent_state(sent_cols)
    Xq = apply_prep(raw.iloc[idx], KEEP, MISS_FLAG, sent_cols, blocks, flags); yq = y[idx]
    nq = [c for c in Xq.columns if pd.api.types.is_numeric_dtype(Xq[c])]
    cq = [c for c in Xq.columns if c not in nq]
    tr_ = [("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                             ("sc", StandardScaler())]), nq)]
    if cq: tr_.append(("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="__missing__")),
                                        ("oh", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))]), cq))
    m_ = Pipeline([("pre", ColumnTransformer(tr_)),
                   ("lr", LogisticRegression(C=1.0, max_iter=2000))])
    return -cross_val_score(m_, Xq, yq,
                            cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE),
                            scoring="neg_log_loss").mean()

SENT_COLS = []
if SENT_DETECTED and SENTINEL_POLICY == "treat":
    SENT_COLS = list(SENT_DETECTED)
    decide("sentinel zeros", f"treat 0 as 'not rated' in {len(SENT_COLS)} col(s)",
           "SENTINEL_POLICY='treat' (set by you); zeros → NaN, median-imputed inside each fold")
elif SENT_DETECTED and SENTINEL_POLICY == "auto":
    _trial = (np.arange(len(y)) if len(y) <= 60_000 else
              train_test_split(np.arange(len(y)), train_size=60_000, stratify=y,
                               random_state=RANDOM_STATE)[0])
    _ll_leave, _ll_treat = _quick_logloss([], _trial), _quick_logloss(list(SENT_DETECTED), _trial)
    if _ll_treat < _ll_leave - 0.002:
        SENT_COLS = list(SENT_DETECTED)
        decide("sentinel zeros", f"treat 0 as 'not rated' in {len(SENT_COLS)} col(s)",
               f"SENTINEL_POLICY='auto': tested both ways by CV ({len(_trial):,} rows); "
               f"log-loss {_ll_leave:.4f} (0 kept) → {_ll_treat:.4f} (0 = not rated)")
    else:
        decide("sentinel zeros", f"left as-is ({len(SENT_DETECTED)} candidate col(s))",
               f"SENTINEL_POLICY='auto': treating 0 as 'not rated' does not help "
               f"(log-loss {_ll_treat:.4f} vs {_ll_leave:.4f}); use 'treat' to force")
elif SENT_DETECTED:
    decide("sentinel zeros", f"left as-is (report only, {len(SENT_DETECTED)} candidate col(s))",
           "SENTINEL_POLICY='report'. Use 'auto' to let CV decide, or 'treat' to force.")
SENT_FLAGS, BLOCKS = _sent_state(SENT_COLS)
for i, b in enumerate(BLOCKS, 1):
    decide("rating blocks", f"block{i} = {len(b)} same-scale cols → mean/min/std",
           "auto-detected; Model B keeps aggregates only")

X = apply_prep(raw, KEEP, MISS_FLAG, SENT_COLS, BLOCKS, SENT_FLAGS)
print(f"Model matrix: {X.shape[0]:,} rows × {X.shape[1]} engineered columns")

n_pos, n_neg = int(y.sum()), int((1 - y).sum()); n_min = min(n_pos, n_neg)
prev = y.mean(); ratio = max(n_pos, n_neg) / n_min
VERDICT = ("balanced" if ratio < 1.2 else "mild" if ratio < 1.5 else "moderate"
           if ratio < 3 else "high" if ratio < 9 else "severe")
decide("class balance",
       (f"classes are {VERDICT}" if VERDICT == "balanced" else f"{VERDICT} imbalance")
       + f" (ratio {ratio:.2f}:1, positive rate {prev:.1%}, minority {n_min:,})",
       {"balanced": "no special handling needed",
        "mild": "plain logistic is fine; tune the threshold, no resampling",
        "moderate": "PR-AUC becomes the headline metric; class weighting tested",
        "high": "PR-AUC / recall-at-precision lead; class weighting tested",
        "severe": "PR-AUC leads; class weighting tested; expect low precision"}[VERDICT])
if n_min < 30:
    raise ValueError(f"Only {n_min} minority cases — too few for a reliable model.")
if n_min < 200:
    warn(f"Only {n_min} minority cases: results will be unstable; read CIs.")

# =============================================================================
# 5 · PREPROCESSOR + MODEL A/B  (+ PATCH 2b: identical-column VIF)
# =============================================================================
NUM_COLS = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
CAT_COLS = [c for c in X.columns if c not in NUM_COLS]

def make_preprocessor():
    num = Pipeline([("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="__missing__")),
                    ("oh", OneHotEncoder(drop="first", handle_unknown="infrequent_if_exist",
                                         min_frequency=0.01, sparse_output=False))])
    tr = []
    if NUM_COLS: tr.append(("num", num, NUM_COLS))
    if CAT_COLS: tr.append(("cat", cat, CAT_COLS))
    ct = ColumnTransformer(tr, verbose_feature_names_out=False)
    ct.set_output(transform="pandas")
    return ct

class KeepCols(BaseEstimator, TransformerMixin):
    def __init__(self, cols=None): self.cols = cols
    def fit(self, X, y=None): return self
    def transform(self, X):
        # A per-fold OneHotEncoder can produce a different set of "infrequent"
        # dummy columns than the one `keepB` was computed from (min_frequency
        # is relative to each fold's own rows), so selecting with X[cols] can
        # KeyError on a column this fold's encoder never created. reindex
        # treats a missing dummy as "0 occurrences of that category here",
        # which is correct, and matches the same pattern already used for
        # scoring new data (see TRAIN_X_COLUMNS reindex below).
        return X if self.cols is None else X.reindex(columns=list(self.cols), fill_value=0)

class PriorShiftLR(BaseEstimator):
    def __init__(self, pipe=None, shift=False): self.pipe = pipe; self.shift = shift
    def fit(self, X, y):
        self.pipe_ = clone(self.pipe).fit(X, y)
        self.logit_shift_ = float(np.log(np.mean(y) / (1 - np.mean(y)))) if self.shift else 0.0
        return self
    def predict_proba(self, X):
        z = self.pipe_.decision_function(X) + self.logit_shift_
        p = 1 / (1 + np.exp(-z)); return np.c_[1 - p, p]

def make_model(C=1.0, class_weight=None, keep=None):
    steps = [("pre", make_preprocessor())]
    if keep is not None: steps.append(("keep", KeepCols(keep)))
    steps.append(("lr", LogisticRegression(C=C, class_weight=class_weight,
                                           solver="lbfgs", max_iter=3000)))
    return PriorShiftLR(Pipeline(steps), shift=(class_weight == "balanced"))

PRE_FULL = make_preprocessor().fit(X)
Z = PRE_FULL.transform(X)
FEATS_ALL = list(Z.columns)
EPV = n_min / len(FEATS_ALL)
print(f"{len(FEATS_ALL)} model features | EPV (minority cases / features) = {EPV:.0f}")
if EPV < 10:
    warn(f"EPV {EPV:.1f} < 10: stronger regularisation used; consider fewer features.")

def vif_series(Zs):
    C = np.corrcoef(Zs.to_numpy().T)
    C = np.nan_to_num(C, nan=0.0); np.fill_diagonal(C, 1.0)
    try: v = np.diag(np.linalg.inv(C))
    except np.linalg.LinAlgError: v = np.diag(np.linalg.pinv(C))
    v = np.where((v <= 0) | ~np.isfinite(v), np.inf, v)
    return pd.Series(v, index=Zs.columns)

def prune_vif(Zs, threshold):
    keep, log = list(Zs.columns), []

    # PATCH 2b: drop near-identical columns FIRST (|corr|>0.999) before standard VIF.
    # On singular matrices, np.linalg.pinv gives finite VIF values — identical
    # columns survive VIF pruning and get arbitrary split coefficients (Telco:
    # 7 identical "No internet service" dummies each got coef -0.1787).
    if len(keep) > 1:
        _corr = Zs[keep].corr().abs()
        _to_drop = {}
        for _i, _c1 in enumerate(keep):
            if _c1 in _to_drop: continue
            for _c2 in keep[_i+1:]:
                if _c2 in _to_drop: continue
                _r = float(_corr.loc[_c1, _c2]) if pd.notna(_corr.loc[_c1, _c2]) else 0.0
                if _r > 0.999:
                    _to_drop[_c2] = _c1
                    log.append((_c2, f"identical to {_c1} (corr={_r:.4f})"))
        for _d in _to_drop:
            keep.remove(_d)
        if _to_drop:
            print(f"  [VIF pre-filter] dropped {len(_to_drop)} near-identical column(s): "
                  f"{list(_to_drop.keys())[:5]}")

    # Then standard VIF pruning
    while len(keep) > 2:
        v = vif_series(Zs[keep]); bad = v[v > threshold]
        if bad.empty: break
        d = bad.idxmax(); log.append((d, float(v[d]))); keep.remove(d)
    return keep, log

Zs = Z.sample(min(len(Z), 100_000), random_state=RANDOM_STATE)
vif0 = vif_series(Zs)
print(f"Max VIF: {vif0.replace(np.inf, 1e9).max():,.1f}  "
      f"({(vif0 > VIF_MAX).sum()} > {VIF_MAX:g})")
block_members = {m for b in BLOCKS for m in b}
if MODEL_B_STYLE == "aggregates_only" and BLOCKS:
    base_B = [f for f in FEATS_ALL if f not in block_members]
    why = f"Model B drops {len(block_members)} raw rating cols, keeps aggregates"
else:
    base_B = list(FEATS_ALL); why = "Model B keeps all, prunes only VIF > limit"
keepB, vif_log = prune_vif(Zs[base_B], VIF_MAX)
decide("collinearity",
       f"Model A = {len(FEATS_ALL)} features (prediction); "
       f"Model B = {len(keepB)} features (interpretation)",
       why + (f"; pruned by VIF: {[d for d,_ in vif_log]}" if vif_log else "; no further pruning"))
rank_B = np.linalg.matrix_rank(Z[keepB].to_numpy()[:100_000])
print(f"Model B rank {rank_B}/{len(keepB)}",
      "→ full rank" if rank_B == len(keepB) else "→ NOT full rank")

# =============================================================================
# 6 · VALIDATION + TUNING + OOF
# =============================================================================
folds = N_FOLDS if n_min >= 50 * N_FOLDS else 3
groups = raw[GROUP_COL].values if GROUP_COL else None

if GROUP_COL:
    n_groups = int(pd.Series(groups).nunique())
    if n_groups < 2:
        warn(f"GROUP_COL='{GROUP_COL}' has {n_groups} usable group(s) "
             f"(all-null or all-identical?). Grouped CV requires ≥2 — "
             f"falling back to stratified CV.")
        GROUP_COL = None
        groups = None
    elif n_groups < folds:
        folds = n_groups
        warn(f"GROUP_COL has only {folds} groups; using {folds} folds.")

if DATE_COL:
    CV_MODE = "time"; why = "DATE_COL → time-ordered validation"
elif GROUP_COL:
    CV_MODE = "group"; why = "GROUP_COL → no group in both train and val"
else:
    CV_MODE = "stratified"; why = "each fold keeps the same positive rate"
decide("validation", f"{folds}-fold {CV_MODE} CV, all predictions out-of-fold", why)

def get_splits():
    idx = np.arange(len(y))
    if CV_MODE == "time":  return list(TimeSeriesSplit(n_splits=folds).split(idx))
    if CV_MODE == "group": return list(GroupKFold(n_splits=folds).split(idx, y, groups))
    return list(StratifiedKFold(n_splits=folds, shuffle=True,
                                random_state=RANDOM_STATE).split(idx, y))
SPLITS = get_splits()
COVERED = np.zeros(len(y), bool)
for _, va in SPLITS: COVERED[va] = True

C_BEST = 1.0
if TUNE_C:
    grid = [0.01, 0.1, 1.0, 10.0] if EPV >= 10 else [0.001, 0.01, 0.1, 1.0]
    sub_idx = (np.arange(len(y)) if len(y) <= 100_000 else
               train_test_split(np.arange(len(y)), train_size=100_000, stratify=y,
                                random_state=RANDOM_STATE)[0])
    scores = {}
    for C in grid:
        m = Pipeline([("pre", make_preprocessor()),
                      ("lr", LogisticRegression(C=C, solver="lbfgs", max_iter=3000))])
        scores[C] = cross_val_score(m, X.iloc[sub_idx], y[sub_idx],
                                    cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE),
                                    scoring="neg_log_loss").mean()
    C_BEST = max(scores, key=scores.get)
    decide("regularisation", f"L2 strength C = {C_BEST:g}",
           "best CV log-loss: " + ", ".join(f"C={k:g}: {-v:.4f}" for k, v in scores.items()))
else:
    decide("regularisation", "C = 1.0", "TUNE_C=False")

def oof_predict(factory):
    oof = np.full(len(y), np.nan); fold_auc = []
    for tr, va in SPLITS:
        m = factory().fit(X.iloc[tr], y[tr])
        p = m.predict_proba(X.iloc[va])[:, 1]; oof[va] = p
        if len(np.unique(y[va])) == 2: fold_auc.append(roc_auc_score(y[va], p))
    return oof, fold_auc

t0 = time.time()
OOF, FOLD_AUC = {}, {}
OOF["A"], FOLD_AUC["A"] = oof_predict(lambda: make_model(C_BEST))
print(f"Model A OOF done ({time.time()-t0:.0f}s)")
OOF["B"], FOLD_AUC["B"] = oof_predict(lambda: make_model(C_BEST, keep=keepB))
print(f"Model B OOF done ({time.time()-t0:.0f}s)")

A_CLASS_WEIGHT = None
if VERDICT in ("moderate", "high", "severe"):
    OOF["A_weighted"], FOLD_AUC["A_weighted"] = oof_predict(
        lambda: make_model(C_BEST, class_weight="balanced"))
    ap_u = average_precision_score(y[COVERED], OOF["A"][COVERED])
    ap_w = average_precision_score(y[COVERED], OOF["A_weighted"][COVERED])
    if ap_w - ap_u > 0.005:
        A_CLASS_WEIGHT = "balanced"
        OOF["A"], OOF["A_unweighted"] = OOF["A_weighted"], OOF["A"]
        decide("class weighting", "USE class_weight='balanced' (prior-shifted)",
               f"CV PR-AUC {ap_u:.4f} → {ap_w:.4f}")
    else:
        decide("class weighting", "do NOT use class weights",
               f"CV PR-AUC {ap_u:.4f} (plain) vs {ap_w:.4f} (weighted): no gain")
else:
    decide("class weighting", "not used", f"imbalance '{VERDICT}' only")
print(f"All OOF predictions ready ({time.time()-t0:.0f}s)")

# =============================================================================
# 7 · EVALUATION ENGINE
# =============================================================================
def sweep_counts(yv, pv, thresholds):
    order = np.argsort(-pv, kind="stable"); ps = pv[order]; ys = yv[order]
    ctp = np.concatenate([[0], np.cumsum(ys)]); P = int(ys.sum()); N = len(ys) - P
    k = np.searchsorted(-ps, -np.asarray(thresholds), side="right")
    tp = ctp[k]; fp = k - tp; fn = P - tp; tn = N - fp
    return tp, fp, fn, tn

def rates(tp, fp, fn, tn):
    tp, fp, fn, tn = [np.asarray(v, float) for v in (tp, fp, fn, tn)]
    with np.errstate(all="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), np.nan)
        rec = tp / (tp + fn); spec = tn / (tn + fp)
        npv = np.where(tn + fn > 0, tn / (tn + fn), np.nan)
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        acc = (tp + tn) / (tp + fp + fn + tn); bacc = (rec + spec) / 2
        den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = np.where(den > 0, (tp * tn - fp * fn) / den, 0.0)
    return dict(precision=prec, recall=rec, specificity=spec, npv=npv, f1=f1,
                accuracy=acc, balanced_accuracy=bacc, mcc=mcc)

GRID = np.round(np.arange(0.001, 1.0, 0.001), 3)
def sweep_table(yv, pv):
    tp, fp, fn, tn = sweep_counts(yv, pv, GRID); r = rates(tp, fp, fn, tn)
    d = pd.DataFrame({"threshold": GRID, "TP": tp, "FP": fp, "FN": fn, "TN": tn, **r})
    d["cost"] = d["FP"] * COST_FP + d["FN"] * COST_FN
    d["youden"] = d["recall"] + d["specificity"] - 1
    return d

def metrics_at(yv, pv, t):
    tp, fp, fn, tn = [int(v[0]) for v in sweep_counts(yv, pv, [t])]
    r = rates(tp, fp, fn, tn)
    out = {"threshold": float(t), "TP": tp, "FP": fp, "FN": fn, "TN": tn,
           **{k: float(v[()]) if np.ndim(v) == 0 else float(v) for k, v in r.items()}}
    out["flagged_%"] = 100 * (tp + fp) / len(yv)
    out["cost_total"] = fp * COST_FP + fn * COST_FN
    out["cost_per_1000"] = 1000 * out["cost_total"] / len(yv)
    return out

def calibration_summary(yv, pv, bins=15):
    pc = np.clip(pv, 1e-6, 1 - 1e-6)
    b = np.minimum((pv * bins).astype(int), bins - 1)
    cal = (pd.DataFrame({"bin": b, "p": pv, "y": yv})
           .groupby("bin").agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size"))
           .reset_index())
    ece = float((cal["n"] * (cal["pred"] - cal["obs"]).abs()).sum() / len(yv))
    lg = np.log(pc / (1 - pc)).reshape(-1, 1)
    cs = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500).fit(lg, yv)
    brier = brier_score_loss(yv, pv); base = yv.mean() * (1 - yv.mean())
    return cal, {"brier": brier, "brier_baseline": base,
                 "brier_skill": 1 - brier / base, "log_loss": log_loss(yv, pc),
                 "ece": ece, "cal_slope": float(cs.coef_[0, 0]),
                 "cal_intercept": float(cs.intercept_[0])}

def bootstrap(yv, pv, thr, reps=150, seed=RANDOM_STATE):
    rs = np.random.RandomState(seed); n = len(yv)
    out = {k: [] for k in ["roc_auc", "pr_auc", "precision", "recall", "cost_per_1000"]}
    for _ in range(reps):
        i = rs.randint(0, n, n); yb, pb = yv[i], pv[i]
        if yb.min() == yb.max(): continue
        out["roc_auc"].append(roc_auc_score(yb, pb))
        out["pr_auc"].append(average_precision_score(yb, pb))
        m = metrics_at(yb, pb, thr)
        out["precision"].append(m["precision"]); out["recall"].append(m["recall"])
        out["cost_per_1000"].append(m["cost_per_1000"])
    return {k: (float(np.nan_to_num(np.nanpercentile(v, 2.5), nan=0.0)),
                float(np.nan_to_num(np.nanpercentile(v, 97.5), nan=0.0)))
            for k, v in out.items()}

def choose_headline():
    r = COST_FP / COST_FN
    extra = (" (read with PR-AUC, because classes are imbalanced)"
             if VERDICT in ("moderate", "high", "severe") else "")
    if r >= 2:
        return "Precision & specificity" + extra, \
               f"FP costs {r:.1f}× FN → raise threshold, avoid false flags"
    if r <= 0.5:
        return "Recall (sensitivity)" + extra, \
               f"FN costs {1/r:.1f}× FP → lower threshold, avoid misses"
    if VERDICT in ("moderate", "high", "severe"):
        return "PR-AUC & F1", \
               f"imbalanced + equal costs: PR-AUC leads (baseline = {prev:.3f})"
    return "ROC-AUC & balanced accuracy", \
           "balanced classes + equal costs: both metric families fair"

HEADLINE, HEADLINE_WHY = choose_headline()
decide("headline metric", HEADLINE, HEADLINE_WHY)

def pick_thresholds(yv, pv):
    sw = sweep_table(yv, pv); T = {}
    T["default 0.5"]      = 0.5
    T["max F1"]           = float(sw.loc[sw["f1"].idxmax(), "threshold"])
    T["max Youden J"]     = float(sw.loc[sw["youden"].idxmax(), "threshold"])
    T["min cost (sweep)"] = float(sw.loc[sw["cost"].idxmin(), "threshold"])
    T["cost formula"]     = float(np.clip(COST_FP / (COST_FP + COST_FN), 0.001, 0.999))
    if CAPACITY_PCT:
        T[f"top {CAPACITY_PCT:g}% capacity"] = float(np.quantile(pv, 1 - CAPACITY_PCT / 100))
    return sw, T

Yc = y[COVERED]
RES = {}
for k in [m for m in OOF if m in ("A", "B", "A_weighted")]:
    pv = OOF[k][COVERED]
    sw, T = pick_thresholds(Yc, pv)
    cal, cs = calibration_summary(Yc, pv)
    RES[k] = {"sweep": sw, "thr": T, "cal": cal, "calsum": cs,
              "roc_auc_pooled": roc_auc_score(Yc, pv),
              "roc_auc_foldmean": float(np.mean(FOLD_AUC[k])),
              "pr_auc": average_precision_score(Yc, pv),
              "at": {n_: metrics_at(Yc, pv, t) for n_, t in T.items()}}
CHOSEN_THR_NAME = "min cost (sweep)"
CHOSEN = RES["A"]["thr"][CHOSEN_THR_NAME]
decide("threshold",
       f"operating threshold = {CHOSEN:.3f} (min cost: FP={COST_FP:g}, FN={COST_FN:g})",
       f"sweep vs textbook t* = cFP/(cFP+cFN) = {RES['A']['thr']['cost formula']:.3f}")

# FIX: choose the threshold on one half, measure its cost on the other half
_h1, _h2 = train_test_split(np.arange(len(Yc)), test_size=0.5, random_state=RANDOM_STATE, stratify=Yc)
def _held(a, b):
    sw_ = sweep_table(Yc[a], OOF["A"][COVERED][a])
    t_ = float(sw_.loc[sw_["cost"].idxmin(), "threshold"])
    return metrics_at(Yc[b], OOF["A"][COVERED][b], t_)
_ha, _hb = _held(_h1, _h2), _held(_h2, _h1)
HELDOUT_THR = {k: float((_ha[k] + _hb[k]) / 2) for k in ("cost_per_1000", "precision", "recall")}
decide("threshold check", f"expect cost per 1,000 of about {HELDOUT_THR['cost_per_1000']:.1f} on new data",
       f"threshold picked and measured on separate halves: precision {HELDOUT_THR['precision']:.3f}, "
       f"recall {HELDOUT_THR['recall']:.3f}")

# PATCH 2c: capacity warning when cost-optimal threshold conflicts with CAPACITY_PCT
if CAPACITY_PCT:
    _flag_pct = 100 * (OOF["A"][COVERED] >= CHOSEN).mean()
    _cap_thr_name = f"top {CAPACITY_PCT:g}% capacity"
    _cap_thr = RES["A"]["thr"].get(_cap_thr_name, None)
    if abs(_flag_pct - CAPACITY_PCT) > 20:
        warn(f"Capacity conflict: CAPACITY_PCT={CAPACITY_PCT}% but cost-optimal "
             f"threshold {CHOSEN:.3f} flags {_flag_pct:.1f}%. "
             f"Cost and capacity constraints point to different thresholds "
             f"— review both before deploying.")
    if _cap_thr is not None:
        decide("capacity-constraint",
               f"cost-optimal threshold ({CHOSEN:.3f}) flags {_flag_pct:.1f}% "
               f"vs stated capacity {CAPACITY_PCT:g}%",
               f"capacity-based threshold would be {_cap_thr:.3f}; "
               f"the two rules disagree by {abs(_flag_pct - CAPACITY_PCT):.1f}pp")

# =============================================================================
# 8 · CALIBRATION (+ PATCH 2d: gate — skip if no gain)
# =============================================================================
CALIB = None
CALIB_OBJ_TYPE = None
CALIB_HELDOUT = None
pvA_cal = None

if RECALIBRATE:
    _p_raw = OOF["A"][COVERED]

    # (a) Production fit
    if CALIB_METHOD == "sigmoid" or len(Yc) < 10_000:
        _lg = np.log(np.clip(_p_raw, 1e-6, 1 - 1e-6) /
                     (1 - np.clip(_p_raw, 1e-6, 1 - 1e-6))).reshape(-1, 1)
        CALIB = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500).fit(_lg, Yc)
        pvA_cal = CALIB.predict_proba(_lg)[:, 1]
        CALIB_OBJ_TYPE = "sigmoid"
        method_used = "Platt (sigmoid)"
    else:
        CALIB = IsotonicRegression(out_of_bounds="clip").fit(_p_raw, Yc)
        pvA_cal = np.clip(CALIB.predict(_p_raw), 0, 1)
        CALIB_OBJ_TYPE = "isotonic"
        method_used = "isotonic"

    # (b) Held-out evaluation
    _p_tr, _p_te, _y_tr, _y_te = train_test_split(
        _p_raw, Yc, test_size=0.5, random_state=RANDOM_STATE, stratify=Yc
    )
    if CALIB_METHOD == "sigmoid" or len(_y_tr) < 5_000:
        _lg_tr = np.log(np.clip(_p_tr, 1e-6, 1-1e-6) /
                        (1-np.clip(_p_tr, 1e-6, 1-1e-6))).reshape(-1, 1)
        _lg_te = np.log(np.clip(_p_te, 1e-6, 1-1e-6) /
                        (1-np.clip(_p_te, 1e-6, 1-1e-6))).reshape(-1, 1)
        _cal_fold = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500).fit(_lg_tr, _y_tr)
        _p_te_cal = _cal_fold.predict_proba(_lg_te)[:, 1]
    else:
        _cal_fold = IsotonicRegression(out_of_bounds="clip").fit(_p_tr, _y_tr)
        _p_te_cal = np.clip(_cal_fold.predict(_p_te), 0, 1)

    _b_pre  = float(brier_score_loss(_y_te, _p_te))
    _b_post = float(brier_score_loss(_y_te, _p_te_cal))
    _, _cs_pre  = calibration_summary(_y_te, _p_te)
    _, _cs_post = calibration_summary(_y_te, _p_te_cal)

    CALIB_HELDOUT = {
        "brier_pre":  _b_pre,                      "brier_post":  _b_post,
        "ece_pre":    float(_cs_pre["ece"]),       "ece_post":    float(_cs_post["ece"]),
        "slope_pre":  float(_cs_pre["cal_slope"]), "slope_post":  float(_cs_post["cal_slope"]),
        "n_eval":     int(len(_y_te)),
        "method":     method_used,
    }

    # PATCH 2d: gate — only APPLY calibration if it helps on held-out
    _improvement = _b_pre - _b_post
    if _improvement < 0.001:
        _orig_type = CALIB_OBJ_TYPE
        CALIB = None
        CALIB_OBJ_TYPE = f"none (tested {_orig_type}, skipped: no held-out improvement)"
        CALIB_HELDOUT["applied"] = False
        decide("calibration",
               f"{method_used} tested but NOT applied (no gain)",
               f"Brier {_b_pre:.4f} → {_b_post:.4f} (Δ = {_improvement:+.4f}, "
               f"below 0.001 threshold) — raw model retained for deployment")
    else:
        CALIB_HELDOUT["applied"] = True
        decide("calibration",
               f"{method_used} recalibration (held-out eval, n={len(_y_te):,})",
               f"Brier {_b_pre:.4f} → {_b_post:.4f} (Δ = {_improvement:+.4f}); "
               f"slope {_cs_pre['cal_slope']:.2f} → {_cs_post['cal_slope']:.2f}; "
               f"ECE {_cs_pre['ece']:.4f} → {_cs_post['ece']:.4f}")

# =============================================================================
# 9 · RESULTS
# =============================================================================
A = RES["A"]; pvA = OOF["A"][COVERED]
ci = bootstrap(Yc, pvA, CHOSEN)
print("=" * 78)
print(f"MODEL A  |  {len(Yc):,} OOF predictions  |  positive rate {prev:.1%}  |  {VERDICT}")
print("=" * 78)
print(f"ROC-AUC  {A['roc_auc_pooled']:.4f}  95% CI [{ci['roc_auc'][0]:.4f}, {ci['roc_auc'][1]:.4f}]  (fold-mean {A['roc_auc_foldmean']:.4f})")
print(f"PR-AUC   {A['pr_auc']:.4f}  95% CI [{ci['pr_auc'][0]:.4f}, {ci['pr_auc'][1]:.4f}]  (no-skill {prev:.4f}, lift ×{A['pr_auc']/prev:.2f})")
cs = A["calsum"]
print(f"Brier    {cs['brier']:.4f}  (baseline {cs['brier_baseline']:.4f}, skill {cs['brier_skill']:.1%})  log-loss {cs['log_loss']:.4f}")
print(f"Calib    slope {cs['cal_slope']:.2f}  intercept {cs['cal_intercept']:.2f}  ECE {cs['ece']:.4f}  (raw OOF, pre-calibration)")
print(f"\nHEADLINE: {HEADLINE}\n  → {HEADLINE_WHY}")
print(f"Model B: ROC-AUC {RES['B']['roc_auc_pooled']:.4f} | PR-AUC {RES['B']['pr_auc']:.4f} | Brier {RES['B']['calsum']['brier']:.4f}   (gap to A: {A['roc_auc_pooled']-RES['B']['roc_auc_pooled']:+.4f})")

cols = ["threshold","TP","FP","FN","TN","precision","recall","specificity","f1",
        "balanced_accuracy","mcc","accuracy","flagged_%","cost_per_1000"]
tbl = pd.DataFrame(A["at"]).T[cols].rename_axis("rule")
print("\nThreshold rules (Model A):"); print(tbl.round(3).to_string())

m = A["at"][CHOSEN_THR_NAME]
flag_all  = 1000 * (Yc == 0).mean() * COST_FP
flag_none = 1000 * Yc.mean() * COST_FN
print(f"\nExpected cost per 1,000 at {CHOSEN:.3f}: {m['cost_per_1000']:.1f}   |   flag all: {flag_all:.1f}   |   flag none: {flag_none:.1f}   |   at 0.5: {A['at']['default 0.5']['cost_per_1000']:.1f}")
print(f"  95% CI precision [{ci['precision'][0]:.3f}, {ci['precision'][1]:.3f}]  recall [{ci['recall'][0]:.3f}, {ci['recall'][1]:.3f}]  cost/1000 [{ci['cost_per_1000'][0]:.1f}, {ci['cost_per_1000'][1]:.1f}]")

# =============================================================================
# 10 · FINAL MODELS, COEFS, IMPORTANCE, WHAT-IF (+ PATCH 2e: polarity)
# =============================================================================
t0 = time.time()
FINAL_A = make_model(C_BEST, class_weight=A_CLASS_WEIGHT).fit(X, y)
FINAL_B = make_model(C_BEST, keep=keepB).fit(X, y)
zA = FINAL_A.pipe_.named_steps["pre"].transform(X)
coefA = FINAL_A.pipe_.named_steps["lr"].coef_[0]
COEF_A = (pd.DataFrame({"feature": zA.columns, "coef_per_SD": coefA,
                        "odds_ratio": np.exp(coefA)})
          .assign(abs_coef=lambda d: d.coef_per_SD.abs())
          .sort_values("abs_coef", ascending=False))

zs = zA.sample(min(50_000, len(zA)), random_state=RANDOM_STATE)
IMP = (pd.DataFrame({"feature": zA.columns,
                     "mean_abs_contribution":
                     np.abs((zs - zs.mean()).to_numpy() * coefA).mean(0)})
       .sort_values("mean_abs_contribution", ascending=False))

COEF_B = None
zB = FINAL_B.pipe_.named_steps["pre"].transform(X)[keepB]
if HAS_SM and rank_B == len(keepB):
    try:
        ss = np.random.RandomState(RANDOM_STATE).choice(len(zB), min(150_000, len(zB)), replace=False)
        Xs = sm.add_constant(zB.iloc[ss].to_numpy(), prepend=True)
        names = ["const"] + keepB
        try: fit = sm.Logit(y[ss], Xs).fit(disp=0, method="newton", maxiter=100)
        except Exception: fit = sm.Logit(y[ss], Xs).fit(disp=0, method="lbfgs", maxiter=1000)
        ci_ = fit.conf_int()
        COEF_B = pd.DataFrame({"feature": names, "coef_per_SD": fit.params,
                               "std_err": fit.bse, "p_value": fit.pvalues,
                               "odds_ratio": np.exp(fit.params),
                               "or_ci_low": np.exp(ci_[:, 0]),
                               "or_ci_high": np.exp(ci_[:, 1])})
        COEF_B = (COEF_B[COEF_B.feature != "const"]
                  .assign(abs_coef=lambda d: d.coef_per_SD.abs())
                  .sort_values("abs_coef", ascending=False))
        decide("inference", "statsmodels p-values and 95% CIs for Model B",
               f"full rank ({rank_B}/{len(keepB)}); fit on {len(ss):,} rows")
    except Exception as e:
        warn(f"statsmodels failed ({type(e).__name__}); sklearn coefs without p-values.")
if COEF_B is None:
    cB = FINAL_B.pipe_.named_steps["lr"].coef_[0]
    COEF_B = (pd.DataFrame({"feature": keepB, "coef_per_SD": cB,
                            "odds_ratio": np.exp(cB)})
              .assign(abs_coef=lambda d: d.coef_per_SD.abs())
              .sort_values("abs_coef", ascending=False))

print("\nModel B — top 10 coefficients:")
print(COEF_B.drop(columns="abs_coef").head(10).round(4).to_string(index=False))
print("\nTop drivers (mean |contribution|, Model A):")
print(IMP.head(10).round(4).to_string(index=False))

WHATIF = None
if RUN_WHATIF:
    cand = [c for b in BLOCKS for c in b] or \
           [c for c in KEEP if prof.loc[prof.column == c, "kind"].iloc[0] == "ordinal"]
    if cand:
        rs = raw.sample(min(len(raw), 80_000), random_state=RANDOM_STATE)
        base = FINAL_A.predict_proba(apply_prep(rs, KEEP, MISS_FLAG, SENT_COLS, BLOCKS, SENT_FLAGS))[:, 1].mean()
        rows = []
        for c in cand:
            r2 = rs.copy(); mx = raw[c].max()
            r2[c] = (np.where(r2[c] == 0, r2[c], np.minimum(r2[c] + 1, mx))
                     if c in SENT_DETECTED else np.minimum(r2[c] + 1, mx))
            lift = 100 * (FINAL_A.predict_proba(apply_prep(r2, KEEP, MISS_FLAG, SENT_COLS, BLOCKS, SENT_FLAGS))[:, 1].mean() - base)
            # PATCH 2e: for bad-outcome targets, a NEGATIVE lift is an improvement
            _sign = 1 if TARGET_IS_GOOD else -1
            rows.append({"lever": c, "lift_pp": lift,
                         "reliable": (lift * _sign) > 0})
        WHATIF = pd.DataFrame(rows).sort_values("lift_pp", ascending=False)
        print("\nWHAT-IF (+1 step, MODEL-PREDICTED association, not causal):")
        if not TARGET_IS_GOOD:
            print("  NOTE: target is a BAD outcome — a NEGATIVE lift is an improvement.")
            print("  'reliable=True' means 'moving this feature reduces the bad outcome'.")
        print(WHATIF.round(3).to_string(index=False))
print(f"Final models fitted ({time.time()-t0:.0f}s)")

# =============================================================================
# 11 · XGBOOST SHADOW
# =============================================================================
XGB_RESULT = None
if RUN_XGB_BENCHMARK and HAS_XGB and len(FEATS_ALL) <= 2000:
    t0 = time.time()
    Z_np = Z[FEATS_ALL].to_numpy()
    oof_xgb = np.full(len(y), np.nan)
    for tr, va in SPLITS:
        mxgb = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                                  eval_metric="logloss", random_state=RANDOM_STATE,
                                  n_jobs=-1, tree_method="hist")
        mxgb.fit(Z_np[tr], y[tr])
        oof_xgb[va] = mxgb.predict_proba(Z_np[va])[:, 1]
    auc_xgb = roc_auc_score(Yc, oof_xgb[COVERED])
    pr_xgb  = average_precision_score(Yc, oof_xgb[COVERED])
    XGB_RESULT = {"auc": auc_xgb, "pr_auc": pr_xgb,
                  "auc_gap_vs_logistic": auc_xgb - A["roc_auc_pooled"],
                  "pr_auc_gap_vs_logistic": pr_xgb - A["pr_auc"]}
    print(f"\nXGBoost shadow: ROC-AUC {auc_xgb:.4f}  PR-AUC {pr_xgb:.4f}")
    print(f"  gap vs logistic: AUC {XGB_RESULT['auc_gap_vs_logistic']:+.4f}  PR-AUC {XGB_RESULT['pr_auc_gap_vs_logistic']:+.4f}")

    _use_pr = VERDICT in ("moderate", "high", "severe")
    _gap = XGB_RESULT["pr_auc_gap_vs_logistic"] if _use_pr else XGB_RESULT["auc_gap_vs_logistic"]
    _metric = "PR-AUC" if _use_pr else "AUC"
    if _gap > 0.05:
        warn(f"GBM {_metric} is {_gap:+.3f} above logistic: interactions matter; "
             f"interpretability has a real cost here. Consider XGBoost for production "
             f"scoring + logistic for explanations.")
    elif _gap > 0.02:
        decide("benchmark", f"GBM substantially better on {_metric}",
               f"{_metric} gap {_gap:+.3f}: interpretability trade-off is meaningful")
    elif _gap > 0.005:
        decide("benchmark", f"GBM modestly better on {_metric}",
               f"{_metric} gap {_gap:+.3f}: logistic is a reasonable interpretable choice")
    else:
        decide("benchmark", f"GBM no better than logistic on {_metric}",
               f"{_metric} gap {_gap:+.3f}: no interpretability cost")

    print(f"XGBoost done ({time.time()-t0:.0f}s)")

# =============================================================================
# 12 · SCORING
# =============================================================================
LAYOUT = {
    "TARGET": TARGET, "POS": str(POS), "NEG": str(NEG),
    "TARGET_IS_GOOD": TARGET_IS_GOOD,
    "PARSED_NUM": PARSED_NUM,
    "KEEP": KEEP, "MISS_FLAG": MISS_FLAG, "SENT_COLS": SENT_COLS,
    "SENT_FLAGS": SENT_FLAGS,
    "BLOCKS": BLOCKS, "NUM_COLS": NUM_COLS, "CAT_COLS": CAT_COLS,
    "FEATS_ALL": FEATS_ALL, "keepB": keepB,
    "TRAIN_X_COLUMNS": list(X.columns),
    "SENTINEL_POLICY": SENTINEL_POLICY,
    "CALIB_METHOD": CALIB_METHOD,
    "COST_FP": COST_FP, "COST_FN": COST_FN, "CHOSEN_THR": float(CHOSEN),
    "VERDICT": VERDICT, "HEADLINE": HEADLINE,
    "SUBPOP_COL": SUBPOP_COL, "SUBPOP_VAL": SUBPOP_VAL,
    "ADVERSE_COL": ADVERSE_COL, "ADVERSE_DIR": ADVERSE_DIR,
    "PRESET": PRESET,
}

def _apply_calibration(cal, p_raw):
    if cal is None: return p_raw
    if hasattr(cal, "predict_proba"):
        lg = np.log(np.clip(p_raw, 1e-6, 1 - 1e-6) /
                    (1 - np.clip(p_raw, 1e-6, 1 - 1e-6))).reshape(-1, 1)
        return cal.predict_proba(lg)[:, 1]
    return cal.predict(p_raw)

def safe_scores(scored):
    cols = [c for c in ID_COLS if c in scored.columns]
    cols += [c for c in ("p_positive_raw", "p_positive", "predicted_class") if c in scored.columns]
    out = scored[cols].copy()
    for c in out.columns:
        if not pd.api.types.is_numeric_dtype(out[c]):
            out[c] = out[c].astype(str).str.replace(r"^([=+\-@\t\r])", r"'\1", regex=True)
    return out

def score_new_data(df, bundle):
    layout = bundle["layout"]
    df = df.copy()
    for c in layout.get("PARSED_NUM", []):
        if c in df.columns: df[c] = pd.to_numeric(df[c], errors="coerce")
    Xs = apply_prep(df, layout["KEEP"], layout["MISS_FLAG"],
                    layout["SENT_COLS"], layout["BLOCKS"],
                    layout.get("SENT_FLAGS"))
    if layout.get("TRAIN_X_COLUMNS"):
        Xs = Xs.reindex(columns=layout["TRAIN_X_COLUMNS"], fill_value=0)
    p_raw = bundle["model"].predict_proba(Xs)[:, 1]
    p_cal = _apply_calibration(bundle["calibration"], p_raw)
    out = df.copy()
    out["p_positive_raw"] = p_raw
    out["p_positive"] = np.clip(p_cal, 0, 1)
    return out

BUNDLE = {"model": FINAL_A, "calibration": CALIB, "layout": LAYOUT}
SCORES_OUT = []
for name, sdf in SCORE_FILES:
    try:
        scored = score_new_data(sdf, BUNDLE)
        mean_p = scored["p_positive"].mean()
        SCORES_OUT.append((name, scored))
        print(f"\nScored '{name}': {len(scored):,} rows | mean p = {mean_p:.4f} "
              f"(training {prev:.4f})")
        if abs(mean_p - prev) > 0.10:
            warn(f"'{name}': mean score {mean_p:.3f} is >10pp from training {prev:.3f}")
        out_csv = os.path.join(OUT_DIR, f"scores_{os.path.splitext(name)[0]}.csv")
        safe_scores(scored).to_csv(out_csv, index=False)
        print(f"  saved → {out_csv}")
    except Exception as e:
        warn(f"Scoring '{name}' failed: {type(e).__name__}: {e}")

# =============================================================================
# 13 · PSI DRIFT
# =============================================================================
def compute_psi(expected, actual, bins=10, eps=1e-6):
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

def compute_psi_categorical(expected, actual, eps=1e-6):
    e = expected.astype(str).value_counts(normalize=True)
    a = actual.astype(str).value_counts(normalize=True)
    cats = sorted(set(e.index) | set(a.index))
    e_pct = np.array([e.get(c, 0.0) for c in cats]) + eps
    a_pct = np.array([a.get(c, 0.0) for c in cats]) + eps
    e_pct /= e_pct.sum(); a_pct /= a_pct.sum()
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))

def drift_report(train_df, score_df, train_probs, score_probs):
    rows = []
    for c in KEEP:
        if c not in train_df.columns or c not in score_df.columns: continue
        if pd.api.types.is_numeric_dtype(train_df[c]) and not pd.api.types.is_bool_dtype(train_df[c]):
            psi = compute_psi(train_df[c].values, score_df[c].values)
            kind = "numeric"
        else:
            psi = compute_psi_categorical(train_df[c], score_df[c])
            kind = "categorical"
        rows.append({"feature": c, "kind": kind, "psi": psi})
    rows.append({"feature": "__score__", "kind": "prediction",
                 "psi": compute_psi(train_probs, score_probs)})
    return pd.DataFrame(rows).sort_values("psi", ascending=False)

for name, scored in SCORES_OUT:
    print(f"\n--- Drift report: train vs '{name}' ---")
    _tr_scores = (np.clip(_apply_calibration(CALIB, OOF["A"][COVERED]), 0, 1)
                  if CALIB is not None else OOF["A"][COVERED])
    dr = drift_report(raw, scored, _tr_scores, scored["p_positive"].values)
    print(dr.round(4).to_string(index=False))
    flagged = dr[dr["psi"] > PSI_WARN]
    if len(flagged):
        warn(f"{len(flagged)} feature(s) drifted with PSI > {PSI_WARN}: "
             f"{flagged['feature'].tolist()[:5]}")
    else:
        print(f"  no feature exceeds PSI {PSI_WARN} — inputs look stable")

# =============================================================================
# 14 · DECISION LOG
# =============================================================================
print(f"\n{len(DECISIONS)} decisions, {len(WARNINGS)} warnings\n")
for i, d in enumerate(DECISIONS, 1):
    print(f"{i:>2}. [{d['stage']}] {d['decision']}\n      because: {d['reason']}")
if WARNINGS:
    print("\nWARNINGS:")
    for w in WARNINGS: print("  -", w)

# =============================================================================
# 15 · SAVE (+ PATCH 2f: TARGET_IS_GOOD in CONFIG_ECHO)
# =============================================================================
CONFIG_ECHO = {k: globals()[k] for k in
               ["PRESET","TARGET","POSITIVE_VALUE","NEGATIVE_VALUE","TARGET_IS_GOOD",
                "COST_FP","COST_FN",
                "CAPACITY_PCT","ID_COLS","DROP_COLS","DATE_COL","GROUP_COL",
                "SENTINEL_POLICY","MAX_MISSING_FRAC","ADD_BLOCK_AGGREGATES",
                "MODEL_B_STYLE","MAX_ROWS","N_FOLDS","RANDOM_STATE","TUNE_C","VIF_MAX",
                "RUN_XGB_BENCHMARK","RECALIBRATE","CALIB_METHOD",
                "SUBPOP_COL","SUBPOP_VAL","ADVERSE_COL","ADVERSE_DIR"]}

tbl.round(5).to_csv(f"{OUT_DIR}/threshold_rules_modelA.csv")
A["sweep"].to_csv(f"{OUT_DIR}/threshold_sweep_modelA.csv", index=False)
pd.DataFrame({k: {**RES[k]["calsum"], "roc_auc_pooled": RES[k]["roc_auc_pooled"],
                  "roc_auc_foldmean": RES[k]["roc_auc_foldmean"],
                  "pr_auc": RES[k]["pr_auc"]} for k in RES}).T.to_csv(
                      f"{OUT_DIR}/model_metrics.csv")
COEF_A.to_csv(f"{OUT_DIR}/coefficients_A.csv", index=False)
COEF_B.to_csv(f"{OUT_DIR}/coefficients_B.csv", index=False)
IMP.to_csv(f"{OUT_DIR}/importance_A.csv", index=False)
if WHATIF is not None: WHATIF.to_csv(f"{OUT_DIR}/whatif.csv", index=False)
if XGB_RESULT is not None:
    json.dump(XGB_RESULT, open(f"{OUT_DIR}/xgb_benchmark.json", "w"), indent=2)

np.savez_compressed(
    f"{OUT_DIR}/predictions.npz",
    y=y, covered=COVERED, chosen_thr=float(CHOSEN),
    oof_A=OOF["A"].astype(np.float32),
    oof_B=OOF["B"].astype(np.float32),
    oof_A_weighted=OOF.get("A_weighted", np.full(len(y), np.nan)).astype(np.float32),
)
with open(f"{OUT_DIR}/model_A.pkl", "wb") as f:
    pickle.dump(BUNDLE, f)
json.dump(LAYOUT, open(f"{OUT_DIR}/feature_layout.json", "w"), indent=2, default=str)
json.dump({"config": CONFIG_ECHO, "positive_class": str(POS), "negative_class": str(NEG),
           "preset": PRESET, "calib_obj_type": CALIB_OBJ_TYPE,
           "calib_heldout": CALIB_HELDOUT,
           "verdict": VERDICT, "headline": HEADLINE,
           "decisions": DECISIONS, "warnings": WARNINGS},
          open(f"{OUT_DIR}/decision_log.json", "w"), indent=2, default=str)
print(f"\nSaved to {OUT_DIR}: {sorted(os.listdir(OUT_DIR))}")

try:
    import shutil
    from google.colab import files
    z = shutil.make_archive("/content/analysis_outputs", "zip", OUT_DIR)
    files.download(z)
except Exception:
    pass

# =============================================================================
# 16 · SELF-CHECK
# =============================================================================
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             matthews_corrcoef, accuracy_score, balanced_accuracy_score)
checks = []
def chk(name, a, b, tol=1e-6): checks.append((name, abs(a - b) <= tol, a, b))

yc, pc = Yc, pvA
r = stats.rankdata(pc); n1 = yc.sum(); n0 = len(yc) - n1
chk("ROC-AUC = Mann-Whitney U",
    (r[yc == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0), A["roc_auc_pooled"], 1e-9)
o = np.argsort(-pc, kind="stable"); ys_ = yc[o]
prec_at = np.cumsum(ys_) / np.arange(1, len(ys_) + 1)
chk("PR-AUC = mean precision at positives", prec_at[ys_ == 1].mean(), A["pr_auc"], 2e-4)
chk("Brier = MSE", float(np.mean((pc - yc) ** 2)), A["calsum"]["brier"], 1e-12)
for nm, t in A["thr"].items():
    pred = (pc >= t).astype(int); s = A["at"][nm]
    tn_, fp_, fn_, tp_ = confusion_matrix(yc, pred, labels=[0, 1]).ravel()
    chk(f"counts @ {nm}",
        float(abs(tp_-s['TP'])+abs(fp_-s['FP'])+abs(fn_-s['FN'])+abs(tn_-s['TN'])), 0.0, 0.0)
    if tp_ + fp_ > 0:
        chk(f"precision @ {nm}", precision_score(yc, pred), s["precision"])
        chk(f"recall @ {nm}", recall_score(yc, pred), s["recall"])
        chk(f"F1 @ {nm}", f1_score(yc, pred), s["f1"])
        chk(f"MCC @ {nm}", matthews_corrcoef(yc, pred), s["mcc"], 1e-9)
        chk(f"acc @ {nm}", accuracy_score(yc, pred), s["accuracy"])
        chk(f"bacc @ {nm}", balanced_accuracy_score(yc, pred), s["balanced_accuracy"])
    chk(f"cost @ {nm}", fp_ * COST_FP + fn_ * COST_FN, s["cost_total"], 1e-6)
brute = [((pc >= t) & (yc == 0)).sum() * COST_FP + ((pc < t) & (yc == 1)).sum() * COST_FN
         for t in A["sweep"]["threshold"].iloc[::25]]
checks.append(("min-cost not beaten by any sampled threshold",
               A["at"][CHOSEN_THR_NAME]["cost_total"] <= min(brute) + 1e-6,
               A["at"][CHOSEN_THR_NAME]["cost_total"], min(brute)))
checks.append(("no missing OOF predictions",
               not np.isnan(OOF["A"][COVERED]).any(), 0, 0))
if CV_MODE == "stratified":
    rr = [y[va].mean() for _, va in SPLITS]
    checks.append(("every fold keeps positive rate (±1pp)",
                   max(abs(np.array(rr) - prev)) < 0.01, max(abs(np.array(rr) - prev)), 0.01))
checks.append(("mean p ≈ real positive rate (±5pp)",
               abs(pc.mean() - yc.mean()) < 0.05, pc.mean(), yc.mean()))

rs = np.random.RandomState(RANDOM_STATE)
pos_i, neg_i = np.where(y == 1)[0], np.where(y == 0)[0]
si = np.r_[rs.choice(pos_i, min(len(pos_i), 3000), replace=False),
           rs.choice(neg_i, min(len(neg_i), 57_000), replace=False)]
yp = rs.permutation(y[si]); n1_, n0_ = yp.sum(), len(yp) - yp.sum()
tol_ = max(0.02, 4 * math.sqrt((n1_ + n0_ + 1) / (12 * n1_ * n0_)))
perm = cross_val_score(
    Pipeline([("pre", make_preprocessor()),
              ("lr", LogisticRegression(C=C_BEST, max_iter=2000))]),
    X.iloc[si], yp, cv=StratifiedKFold(3, shuffle=True, random_state=1),
    scoring="roc_auc").mean()
checks.append((f"shuffled-label AUC ≈ 0.5 (got {perm:.3f}, ±{tol_:.3f})",
               abs(perm - 0.5) < tol_, perm, 0.5))

ok = 0
for name, passed, a, b in checks:
    ok += passed
    print(("PASS  " if passed else "FAIL  ") + name
          + ("" if passed else f"   (got {a:.6g}, expected {b:.6g})"))
print(f"\n{ok}/{len(checks)} checks passed"
      + ("  ✔ metrics independently verified" if ok == len(checks)
         else "  ✘ DO NOT TRUST until FAILs are explained"))
