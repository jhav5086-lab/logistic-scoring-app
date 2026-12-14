# 📊 Logistic Scoring Studio

A generalized logistic regression pipeline that turns a CSV with a two-class outcome into a tested model, a cost-based decision threshold and a PDF report.

[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://logistic-scoring-app-ntdl48ydemphngjlrbbzdn.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5+-F7931E?logo=scikitlearn&logoColor=white)

## 📑 Table of Contents
- [Overview](#-overview)
- [Current Limitations](#️-current-limitations)
- [The Guardrails](#️-the-guardrails)
- [Features](#-features)
- [Data Inputs](#-data-inputs)
- [Architecture](#-architecture)
- [Quick Start](#-quick-start)
- [Configuration](#️-configuration)
- [Tech Stack](#-tech-stack)
- [License](#-license)

## 📌 Overview
Many classification notebooks stop at an accuracy score. This app goes further: it prepares the data, tests two logistic models, picks a decision threshold from your business costs and writes down why it made each choice.

It works for problems such as churn, default, fraud and customer satisfaction.

## ⚠️ Current Limitations
- Two-class outcomes only.
- Results describe associations in your data, not proven cause and effect.
- Testing is done within the uploaded data, so performance on a different population is not guaranteed.
- Large files may exceed the memory of free cloud hosting. Lower **Max training rows** if a run stops.

## 🛡️ The Guardrails
These checks reduce common modelling mistakes. They do not remove the need for judgement.

- **Self-checks:** reported metrics are recalculated independently, including a shuffled-label test.
- **Calibration gate:** recalibration is applied only when it improves the Brier score enough to matter.
- **Leakage:** you can drop columns that are only known after the outcome. The Lending Club preset drops a list of them.
- **Drift report:** when you score new data, it is compared with the training data.
- **Decision log:** choices and warnings are saved with the outputs.

## ✨ Features
- Automated data profiling and feature preparation
- Cross-validated logistic regression with coefficients and feature importance
- Threshold selection from the cost of false alarms and misses
- Optional XGBoost benchmark
- Scoring of new records
- PDF report and ZIP of all outputs

## 📂 Data Inputs
- **Training file (required):** a CSV with one two-class outcome column.
- **Scoring file (optional):** a CSV with the same feature columns.

| Preset | Outcome column |
|---|---|
| `flight_satisfaction` | `satisfaction` |
| `telco_churn` | `Churn` |
| `bank_churn` | `Exited` |
| `credit_default` | `default` |
| `creditcard_fraud` | `Class` |
| `lending_club` | `loan_status` |
| `custom` | chosen in the app |

Datasets are not included in this repository.

## 🧱 Architecture
```mermaid
flowchart LR
    A[CSV upload] --> B[app.py]
    B --> C[runner.py]
    C --> D[pipeline.py<br>train and test]
    D --> E[score.py<br>optional]
    D --> F[report.py]
    E --> F
    F --> G[PDF and ZIP]
```

## 🚀 Quick Start
```bash
git clone https://github.com/jhav5086-lab/logistic-scoring-app.git
cd logistic-scoring-app
pip install -r requirements.txt
streamlit run app.py
```

## ⚙️ Configuration
Pick a preset or `custom` in the sidebar, then set:

- **Cost of a false alarm** and **cost of a miss**
- **Max training rows**
- **Compare with XGBoost**

Preset details live in `engine/presets.py`.

## 🧰 Tech Stack
Streamlit, pandas, NumPy, SciPy, scikit-learn, statsmodels, XGBoost, Matplotlib and fpdf2.

## 📄 License
Proprietary. All rights reserved. See [LICENSE](LICENSE).
