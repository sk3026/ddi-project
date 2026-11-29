# Drug-Drug Interaction Predictor

A Streamlit dashboard for predicting DrugBank drug-drug interactions using a 3-Layer Residual GCN model.

## Setup

Open a terminal in this folder.

### Windows Git Bash

```bash
python -m venv venv
source venv/Scripts/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

### Windows PowerShell

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.

## Files

- `ddi_predictor.py` — model implementation (not modified)
- `ddi_deployment_model.pt` — trained checkpoint (not modified)
- `app.py` — Streamlit dashboard
- `requirements.txt` — Python dependencies

Keep `ddi_predictor.py`, `ddi_deployment_model.pt`, and `app.py` in the same folder.
# ddi-project
