# Drug-Drug Interaction (DDI) Prediction System

An end-to-end Graph Neural Network (GNN) pipeline and interactive **Streamlit** web dashboard for predicting pharmacological Drug-Drug Interactions across **86 interaction classes** directly from molecular graph structures.

---

## Key Highlights

* **Model Architecture:** 3-Layer Residual Graph Convolutional Network (GCN) with LayerNorm, GELU activations, dual global pooling (Mean + Max), and symmetric pairwise interaction fusion ($[h_1, h_2, \vert h_1 - h_2 \vert, h_1 \odot h_2]$).
* **Molecular Featurization:** 32-dimensional atom node embeddings extracted via RDKit (one-hot atom types, degree, hybridization, hydrogen count, formal charge, aromaticity, ring membership, chirality, and normalized atomic number).
* **Performance:** Trained on 79,197 DrugBank interaction pairs across 1,705 unique drugs, achieving **95.10% validation accuracy**.
* **Self-Contained Inference:** All trained weights, class mechanism descriptions, and DrugBank ID-to-SMILES mappings are bundled into `ddi_deployment_model.pt` (~2.9 MB) with zero external dataset dependencies at runtime.

---

## Project Structure

```text
ddi-project/
├── app.py                     # Interactive Streamlit dashboard (Single Pair & Batch CSV Screening)
├── ddi_predictor.py           # Standalone PyTorch + RDKit inference module (DDIPredictor)
├── ddi_deployment_model.pt    # Self-contained model checkpoint, class labels & DrugBank ID map
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation
```

---

## Quickstart & Local Setup

### 1. Clone the Repository
```bash
git clone https://github.com/sk3026/ddi-project.git
cd ddi-project
```

### 2. Create a Virtual Environment & Install Dependencies

**Windows (Git Bash):**
```bash
python -m venv venv
source venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Windows (Command Prompt / PowerShell):**
```cmd
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Launch the Streamlit Dashboard
```bash
streamlit run app.py
```
The dashboard will open automatically at `http://localhost:8501`.

---

## Usage Guide

### 1. Single Pair Analysis
* **DrugBank ID Mode:** Select any two indexed DrugBank IDs from the searchable dropdowns (e.g., `DB06700` + `DB00502`).
* **Custom SMILES Mode:** Switch to **Custom SMILES Text** in the sidebar and paste any valid SMILES strings—for example:
  * **Aspirin:** `CC(=O)OC1=CC=CC=C1C(=O)O`
  * **Warfarin:** `CC(=O)CC(C1=CC=CC=C1)C2=C(O)C3=CC=CC=C3OC2=O`
* View the primary predicted interaction mechanism, confidence score, 2D RDKit molecular structures, and Top-$K$ probability distribution chart.

### 2. Batch CSV Screening
Upload a `.csv` file containing `drug_1` and `drug_2` columns (accepts DrugBank IDs, raw SMILES, or a mix of both):

```csv
drug_1,drug_2
DB06700,DB00502
DB01433,DB00283
CC(=O)OC1=CC=CC=C1C(=O)O,CN1C=NC2=C1C(=O)N(C(=O)N2C)C
```
Download the batch predictions directly as a CSV report from the dashboard.

### 3. Programmatic Python Usage
```python
from ddi_predictor import DDIPredictor

predictor = DDIPredictor("ddi_deployment_model.pt")
result = predictor.predict("DB06700", "DB00502", top_k=3)

print(result["top_prediction"])
```

---

## Tech Stack

* **Deep Learning & Graph Modeling:** PyTorch, RDKit
* **Frontend & Visualization:** Streamlit, Plotly, Pillow
* **Data Processing:** Pandas, NumPy

---

## Disclaimer

This tool is built for academic and research purposes only and should not be used as a substitute for professional clinical or medical advice.