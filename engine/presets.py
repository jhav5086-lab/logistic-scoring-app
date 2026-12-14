"""Dataset presets, copied from notebook Cell 1."""
PRESETS = {
    "flight_satisfaction": dict(
        TARGET="satisfaction", POSITIVE_VALUE=None, NEGATIVE_VALUE=None,
        TARGET_IS_GOOD=True,        # ← NEW: satisfied = good outcome
        COST_FP=1.0, COST_FN=1.0, CAPACITY_PCT=None,
        ID_COLS=["id"], DROP_COLS=[], DATE_COL=None, GROUP_COL=None,
        SENTINEL_POLICY="auto", MAX_MISSING_FRAC=0.30,
        ADD_BLOCK_AGGREGATES=True, MODEL_B_STYLE="aggregates_only",
        RECALIBRATE=True, CALIB_METHOD="isotonic",
        MAX_ROWS=300_000, N_FOLDS=5, TUNE_C=True, VIF_MAX=10.0,
        RUN_WHATIF=True, RUN_XGB_BENCHMARK=True, PSI_WARN=0.25,
        SUBPOP_COL="Type of Travel", SUBPOP_VAL="Business travel",
        ADVERSE_COL=None, ADVERSE_DIR=-1,
    ),
    "telco_churn": dict(
        TARGET="Churn", POSITIVE_VALUE="Yes", NEGATIVE_VALUE="No",
        TARGET_IS_GOOD=False,       # ← NEW: churn = bad outcome
        COST_FP=1.0, COST_FN=5.0, CAPACITY_PCT=15,
        ID_COLS=["customerID"], DROP_COLS=[], DATE_COL=None, GROUP_COL=None,
        SENTINEL_POLICY="report", MAX_MISSING_FRAC=0.30,
        ADD_BLOCK_AGGREGATES=True, MODEL_B_STYLE="aggregates_only",
        RECALIBRATE=True, CALIB_METHOD="sigmoid",
        MAX_ROWS=None, N_FOLDS=5, TUNE_C=True, VIF_MAX=10.0,
        RUN_WHATIF=True, RUN_XGB_BENCHMARK=True, PSI_WARN=0.25,
        SUBPOP_COL="Contract", SUBPOP_VAL="Month-to-month",
        ADVERSE_COL="tenure", ADVERSE_DIR=-1,
    ),
    "bank_churn": dict(
        TARGET="Exited", POSITIVE_VALUE=1, NEGATIVE_VALUE=0,
        TARGET_IS_GOOD=False,       # ← NEW: exited = bad outcome
        COST_FP=1.0, COST_FN=5.0, CAPACITY_PCT=20,
        ID_COLS=["RowNumber", "CustomerId", "Surname"],
        DROP_COLS=["Complain"], DATE_COL=None, GROUP_COL=None,
        SENTINEL_POLICY="report", MAX_MISSING_FRAC=0.30,
        ADD_BLOCK_AGGREGATES=True, MODEL_B_STYLE="aggregates_only",
        RECALIBRATE=True, CALIB_METHOD="sigmoid",
        MAX_ROWS=None, N_FOLDS=5, TUNE_C=True, VIF_MAX=10.0,
        RUN_WHATIF=True, RUN_XGB_BENCHMARK=True, PSI_WARN=0.25,
        SUBPOP_COL="Geography", SUBPOP_VAL="Germany",
        ADVERSE_COL="Age", ADVERSE_DIR=+1,
    ),
    "credit_default": dict(
        TARGET="default", POSITIVE_VALUE=1, NEGATIVE_VALUE=0,
        TARGET_IS_GOOD=False,       # ← NEW: default = bad outcome
        COST_FP=1.0, COST_FN=10.0, CAPACITY_PCT=None,
        ID_COLS=[], DROP_COLS=[], DATE_COL=None, GROUP_COL=None,
        SENTINEL_POLICY="report", MAX_MISSING_FRAC=0.30,
        ADD_BLOCK_AGGREGATES=True, MODEL_B_STYLE="aggregates_only",
        RECALIBRATE=True, CALIB_METHOD="isotonic",
        MAX_ROWS=None, N_FOLDS=5, TUNE_C=True, VIF_MAX=10.0,
        RUN_WHATIF=True, RUN_XGB_BENCHMARK=True, PSI_WARN=0.25,
        SUBPOP_COL="EDUCATION", SUBPOP_VAL=3,
        ADVERSE_COL="PAY_0", ADVERSE_DIR=+1,
    ),
    # =================================================================
    # Kaggle Credit Card Fraud Detection
    #   - file: creditcard.csv (144 MB, 284,807 rows, 31 cols)
    #   - target: Class (1 = fraud, 0 = normal), 0.172% positive rate
    #   - features V1..V28 are PCA-transformed (not interpretable)
    #   - severe imbalance → PR-AUC headline; 492 positives → Platt
    # =================================================================
    "creditcard_fraud": dict(
        TARGET="Class", POSITIVE_VALUE=1, NEGATIVE_VALUE=0,
        TARGET_IS_GOOD=False,       # ← NEW: fraud = bad outcome
        COST_FP=1.0, COST_FN=20.0, CAPACITY_PCT=None,
        ID_COLS=[], DROP_COLS=[], DATE_COL=None, GROUP_COL=None,
        SENTINEL_POLICY="report", MAX_MISSING_FRAC=0.30,
        ADD_BLOCK_AGGREGATES=True, MODEL_B_STYLE="aggregates_only",
        RECALIBRATE=True, CALIB_METHOD="sigmoid",
        MAX_ROWS=None, N_FOLDS=5, TUNE_C=True, VIF_MAX=10.0,
        RUN_WHATIF=True, RUN_XGB_BENCHMARK=True, PSI_WARN=0.25,
        SUBPOP_COL=None, SUBPOP_VAL=None,
        ADVERSE_COL=None, ADVERSE_DIR=+1,
    ),
    # =================================================================
    # Lending Club Loan Default
    #   DATE_COL / GROUP_COL are None because raw Kaggle file has:
    #     - issue_d     = string "Dec-2015"  → would sort alphabetically
    #     - member_id   = 100% null in pre-2012 subsample
    #   To enable temporal/group CV later, preprocess the CSV first:
    #     df["issue_d"]   = pd.to_datetime(df["issue_d"], format="%b-%Y")
    #     df["member_id"] = df["member_id"].fillna("UNK_" + df["id"].astype(str))
    #   then set DATE_COL="issue_d" and/or GROUP_COL="member_id" here.
    # =================================================================
    "lending_club": dict(
        TARGET="loan_status", POSITIVE_VALUE="Charged Off", NEGATIVE_VALUE="Fully Paid",
        TARGET_IS_GOOD=False,       # ← NEW: charged off = bad outcome
        COST_FP=1.0, COST_FN=10.0, CAPACITY_PCT=None,
        ID_COLS=["id", "member_id"],
        DROP_COLS=["desc", "title", "emp_title", "zip_code",
                   # FIX: only known AFTER the loan is issued (leakage)
                   "out_prncp", "out_prncp_inv", "total_pymnt", "total_pymnt_inv", "total_rec_prncp",
                   "total_rec_int", "total_rec_late_fee", "recoveries", "collection_recovery_fee",
                   "last_pymnt_d", "last_pymnt_amnt", "next_pymnt_d", "last_credit_pull_d",
                   "last_fico_range_high", "last_fico_range_low", "pymnt_plan", "hardship_flag",
                   "debt_settlement_flag", "debt_settlement_flag_date", "settlement_status",
                   "settlement_date", "settlement_amount", "settlement_percentage", "settlement_term"],
        DATE_COL=None, GROUP_COL=None,        # ← CHANGED: both None for raw subsample
        SENTINEL_POLICY="report", MAX_MISSING_FRAC=0.30,
        ADD_BLOCK_AGGREGATES=True, MODEL_B_STYLE="aggregates_only",
        RECALIBRATE=True, CALIB_METHOD="isotonic",
        MAX_ROWS=1_000_000, N_FOLDS=5, TUNE_C=True, VIF_MAX=10.0,
        RUN_WHATIF=True, RUN_XGB_BENCHMARK=True, PSI_WARN=0.25,
        SUBPOP_COL="grade", SUBPOP_VAL="G",
        ADVERSE_COL="dti", ADVERSE_DIR=+1,
    ),
    # fill this in for a new dataset
    "custom": dict(
        TARGET=None, POSITIVE_VALUE=None, NEGATIVE_VALUE=None,
        TARGET_IS_GOOD=True,        # ← NEW default; override if target is a bad outcome
        COST_FP=1.0, COST_FN=1.0, CAPACITY_PCT=None,
        ID_COLS=[], DROP_COLS=[], DATE_COL=None, GROUP_COL=None,
        SENTINEL_POLICY="report", MAX_MISSING_FRAC=0.30,
        ADD_BLOCK_AGGREGATES=True, MODEL_B_STYLE="aggregates_only",
        RECALIBRATE=True, CALIB_METHOD="isotonic",
        MAX_ROWS=None, N_FOLDS=5, TUNE_C=True, VIF_MAX=10.0,
        RUN_WHATIF=True, RUN_XGB_BENCHMARK=True, PSI_WARN=0.25,
        SUBPOP_COL=None, SUBPOP_VAL=None,
        ADVERSE_COL=None, ADVERSE_DIR=-1,
    ),
}
