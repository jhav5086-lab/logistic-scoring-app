# Logistic Scoring Studio

A Streamlit app that turns a CSV with a two-class outcome into a tested logistic regression model,
a cost-based decision threshold and a PDF report.

## What it does
- Profiles the data, prepares features and records every decision it makes
- Cross-validates two logistic models and checks calibration
- Picks a threshold from your cost of a false alarm and cost of a miss
- Optionally compares against XGBoost
- Optionally scores a new file and reports drift
- Exports a PDF report, coefficients, metrics and the fitted model

## Presets
| Preset | Outcome column |
|---|---|
| flight_satisfaction | `satisfaction` |
| telco_churn | `Churn` |
| bank_churn | `Exited` |
| credit_default | `default` |
| creditcard_fraud | `Class` |
| lending_club | `loan_status` |
| custom | chosen in the app |

Datasets are not included in this repository.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project layout
```
app.py             user interface
runner.py          runs the engine in a separate process
engine/presets.py  dataset settings
engine/pipeline.py model training and testing
engine/score.py    scoring and drift
engine/report.py   PDF report
```

## Limits
- Two-class outcomes only.
- Large files may exceed free hosting memory; lower **Max training rows**.
- Results describe associations in your data, not proven cause and effect.
- Check for leakage: drop any column that is only known after the outcome.
- `model_A.pkl` refers to classes defined while the pipeline runs, so it does not load in a
  plain script. Use the app's scoring upload. Never open pickle files from untrusted sources.
