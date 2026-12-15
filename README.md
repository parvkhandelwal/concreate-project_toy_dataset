# Tender Bid Intelligence

Synthetic pipeline and Streamlit demonstration for the project proposal.

## Setup

1. `py -3.12 -m venv .venv`
2. `.venv\Scripts\python.exe -m pip install -r requirements.txt`

## Run pipeline

```powershell
.\.venv\Scripts\python.exe generate_synthetic.py
.\.venv\Scripts\python.exe audit.py
.\.venv\Scripts\python.exe clean.py
.\.venv\Scripts\python.exe features.py
.\.venv\Scripts\python.exe baselines.py
.\.venv\Scripts\python.exe evaluate.py
```

## Run app

`.\.venv\Scripts\streamlit.exe run app.py`

## Outputs

- `data/`: raw, cleaned, feature tables, and cleaning log
- `results/`: audit, baselines, and evaluation outputs
- `report.md`: final report skeleton

## App URL 

https://concreate-projecttoydataset-lyznw73vrltrzgicmxz8d4.streamlit.app/
