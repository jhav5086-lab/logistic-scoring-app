"""Streamlit front end for the logistic scoring pipeline."""
import io
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from collections import deque

import pandas as pd
import streamlit as st

from engine.presets import PRESETS

HERE = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(page_title="Logistic Scoring Studio", page_icon="📊", layout="wide")
st.title("Logistic Scoring Studio")
st.caption("Upload a CSV with a two-class outcome. Get a tested model, decision threshold and PDF report.")

data_file = st.sidebar.file_uploader("1. Training data (CSV with the outcome column)", type="csv")
score_file = st.sidebar.file_uploader("2. New data to score (optional)", type="csv")
if not data_file:
    st.info("Upload a training CSV in the sidebar to begin.")
    st.stop()

head = pd.read_csv(data_file, nrows=500)
data_file.seek(0)
cols = list(head.columns)
st.dataframe(head.head(5), width="stretch")

# suggest the preset whose target column is in the file
names = list(PRESETS)
guess = next((n for n in names if PRESETS[n]["TARGET"] in cols), "custom")
preset = st.sidebar.selectbox("3. Preset", names, index=names.index(guess))
base = PRESETS[preset]
over = {}

if preset == "custom":
    over["TARGET"] = st.sidebar.selectbox("Outcome column", cols, index=len(cols) - 1)
    values = [str(v) for v in head[over["TARGET"]].dropna().unique()][:20]
    if values:
        over["POSITIVE_VALUE"] = st.sidebar.selectbox("Value to predict (positive class)", values)
        others = [v for v in values if v != over["POSITIVE_VALUE"]]
        if len(others) > 1:
            over["NEGATIVE_VALUE"] = st.sidebar.selectbox("Negative class", others)
    over["TARGET_IS_GOOD"] = st.sidebar.checkbox("The positive class is a good outcome", value=False)
    over["ID_COLS"] = st.sidebar.multiselect("ID columns", [c for c in cols if c != over["TARGET"]])
    over["DROP_COLS"] = st.sidebar.multiselect(
        "Columns to drop (anything known only after the outcome)",
        [c for c in cols if c != over["TARGET"]])
elif base["TARGET"] not in cols:
    st.error(f"The '{preset}' preset needs a '{base['TARGET']}' column. Choose another preset.")
    st.stop()

with st.sidebar.expander("Costs and run size"):
    over["COST_FP"] = st.number_input("Cost of a false alarm", 0.1, value=float(base["COST_FP"]), key=preset + "fp")
    over["COST_FN"] = st.number_input("Cost of a miss", 0.1, value=float(base["COST_FN"]), key=preset + "fn")
    limit = st.number_input("Max training rows", 1000, 1_000_000, 100_000, step=10_000)
    over["MAX_ROWS"] = int(min(limit, base["MAX_ROWS"] or limit))
    over["RUN_XGB_BENCHMARK"] = st.checkbox("Compare with XGBoost", value=True)

if st.sidebar.button("Run model", type="primary"):
    st.session_state.pop("result", None)
    with tempfile.TemporaryDirectory() as tmp:
        job = {"preset": preset, "overrides": over, "out_dir": os.path.join(tmp, "out"),
               "data_path": os.path.join(tmp, "train.csv"), "score_path": None}
        with open(job["data_path"], "wb") as f:
            f.write(data_file.getbuffer())
        if score_file:
            job["score_path"] = os.path.join(tmp, "score.csv")
            with open(job["score_path"], "wb") as f:
                f.write(score_file.getbuffer())
        job_path = os.path.join(tmp, "job.json")
        with open(job_path, "w") as f:
            json.dump(job, f)

        tail = deque(maxlen=25)
        box = st.empty()
        with st.spinner("Training and testing the model. This can take several minutes..."):
            proc = subprocess.Popen(
                [sys.executable, "-u", os.path.join(HERE, "runner.py"), job_path],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                encoding="utf-8", errors="replace",
                env={**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"})
            for line in proc.stdout:
                tail.append(line.rstrip())
                box.code("\n".join(tail))
            proc.wait()

        out = job["out_dir"]
        if proc.returncode != 0 or not os.path.exists(os.path.join(out, "report.pdf")):
            st.error("The run failed. The last lines of the log are shown above. "
                     "If it stopped without an error, try fewer rows (memory limit).")
            st.stop()
        box.empty()

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for name in os.listdir(out):
                path = os.path.join(out, name)
                if os.path.isfile(path):
                    z.write(path, name)
        with open(os.path.join(out, "decision_log.json")) as f:
            log = json.load(f)
        with open(os.path.join(out, "report.pdf"), "rb") as f:
            pdf = f.read()
        st.session_state["result"] = {
            "pdf": pdf, "zip": buf.getvalue(), "log": log,
            "metrics": pd.read_csv(os.path.join(out, "model_metrics.csv"), index_col=0)}

res = st.session_state.get("result")
if res:
    st.header("Results")
    st.subheader("Model comparison")
    st.dataframe(res["metrics"].round(4), width="stretch")
    for w in res["log"].get("warnings", []):
        st.warning(w)
    c1, c2 = st.columns(2)
    c1.download_button("Download PDF report", res["pdf"], "report.pdf", "application/pdf")
    c2.download_button("Download all outputs (ZIP)", res["zip"], "outputs.zip", "application/zip")
    with st.expander("Decisions the pipeline made"):
        st.dataframe(pd.DataFrame(res["log"].get("decisions", [])), width="stretch")
