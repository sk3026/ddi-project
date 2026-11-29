import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from rdkit import Chem
from rdkit.Chem import Draw

from ddi_predictor import DDIPredictor


@st.cache_resource
def load_predictor():
    return DDIPredictor("ddi_deployment_model.pt")


predictor = load_predictor()

st.set_page_config(
    page_title="Drug-Drug Interaction Predictor",
    page_icon="💊",
    layout="wide",
)

st.title("💊 Drug-Drug Interaction Predictor")
st.caption("Predict interaction type and risk from molecular structures")

with st.sidebar:
    st.header("Model Details")
    st.markdown("**Architecture**  ")
    st.info("3-Layer Residual GCN")
    st.metric("Interaction Classes", "86")
    st.metric("Validation Accuracy", "95.10%")
    st.metric("Indexed DrugBank IDs", f"{len(predictor.drug_id_to_smiles):,}")

    st.divider()
    st.subheader("Input Settings")
    input_mode = st.radio(
        "Input mode",
        ("DrugBank ID Dropdown", "Custom SMILES Text"),
        horizontal=False,
    )
    top_k = st.slider("Top-K predictions", min_value=1, max_value=8, value=5)


def canonical_smiles(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def render_molecule(label, smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        st.error(f"Could not render molecule for {label}: invalid SMILES")
        return
    image = Draw.MolToImage(mol, size=(420, 280))
    canonical = Chem.MolToSmiles(mol)
    st.image(image, use_container_width=True, caption=f"{label}")
    st.code(canonical, language="text")


def results_table(result):
    rows = [{
        "Rank": rank,
        "Interaction ID": item["interaction_type_id"],
        "Confidence": f'{item["confidence_percent"]:.2f}%',
        "Mechanism Description": item["description"],
    } for rank, item in enumerate(result["top_k_predictions"], start=1)]
    return pd.DataFrame(rows)


tab1, tab2 = st.tabs(["Single Pair Analysis", "Batch CSV Screening"])

with tab1:
    ids = sorted(predictor.drug_id_to_smiles.keys())

    left, right = st.columns(2)
    with left:
        st.subheader("Drug 1")
        if input_mode == "DrugBank ID Dropdown":
            drug_1 = st.selectbox("Select Drug 1", ids, index=ids.index("DB06700") if "DB06700" in ids else 0)
        else:
            drug_1 = st.text_input("Custom SMILES for Drug 1", value="CN(C)CC(c1ccc(O)cc1)C1(O)CCCCC1")

    with right:
        st.subheader("Drug 2")
        if input_mode == "DrugBank ID Dropdown":
            drug_2 = st.selectbox("Select Drug 2", ids, index=ids.index("DB00502") if "DB00502" in ids else 0)
        else:
            drug_2 = st.text_input("Custom SMILES for Drug 2", value="O=C(CCCN1CCC(O)(c2ccc(Cl)cc2)CC1)c1ccc(F)cc1")

    predict_clicked = st.button("Predict Interaction", type="primary", use_container_width=True)

    if predict_clicked:
        if not str(drug_1).strip() or not str(drug_2).strip():
            st.error("Please provide both drug inputs.")
        else:
            try:
                result = predictor.predict(drug_1, drug_2, top_k=top_k)

                top = result["top_prediction"]
                st.markdown(
                    f"<div style='background:#e8f1ff;border-left:6px solid #4c78a8;padding:18px;border-radius:8px;margin:12px 0;'>"
                    f"<h3 style='margin:0;'>Top Interaction: Class {top['interaction_type_id']}</h3>"
                    f"<p style='margin:6px 0 4px;font-size:18px;'><b>Confidence:</b> {top['confidence_percent']:.2f}%</p>"
                    f"<p style='margin:0;'> {top['description']} </p></div>",
                    unsafe_allow_html=True,
                )

                mol_col1, mol_col2 = st.columns(2)
                with mol_col1:
                    st.subheader("Drug 1 Structure")
                    render_molecule(str(drug_1), result["smiles_1"])
                with mol_col2:
                    st.subheader("Drug 2 Structure")
                    render_molecule(str(drug_2), result["smiles_2"])

                chart_col, table_col = st.columns([1, 1])
                with chart_col:
                    st.subheader("Top-K Probability Chart")
                    preds = result["top_k_predictions"]
                    labels = [f"Class {p['interaction_type_id']}" for p in preds]
                    values = [p["confidence_percent"] for p in preds]
                    fig = go.Figure(go.Bar(
                        x=values,
                        y=labels,
                        orientation="h",
                        marker=dict(color="#4c78a8"),
                        text=[f"{v:.2f}%" for v in values],
                        textposition="outside",
                    ))
                    fig.update_layout(
                        height=430,
                        margin=dict(l=20, r=20, t=20, b=20),
                        xaxis=dict(title="Confidence (%)", range=[0, max(values) * 1.15]),
                        yaxis=dict(title="", autorange="reversed"),
                    )
                    st.plotly_chart(fig, use_container_width=True)

                with table_col:
                    st.subheader("Prediction Results")
                    st.dataframe(results_table(result), use_container_width=True, hide_index=True)

            except ValueError as exc:
                st.error(f"Invalid input: {exc}")
            except KeyError as exc:
                st.error(f"Unknown DrugBank ID: {exc}")
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

with tab2:
    st.subheader("Batch CSV Screening")
    uploaded = st.file_uploader("Upload a CSV containing `drug_1` and `drug_2` columns", type=["csv"])

    if uploaded is not None:
        try:
            batch = pd.read_csv(uploaded)
            required = {"drug_1", "drug_2"}
            missing = required - set(batch.columns)
            if missing:
                st.error(f"Missing required column(s): {', '.join(sorted(missing))}")
            else:
                run_batch = st.button("Run Batch Screening", type="primary")
                if run_batch:
                    rows = []
                    progress = st.progress(0)
                    status = st.empty()
                    for index, row in batch.iterrows():
                        drug_1 = str(row["drug_1"]).strip()
                        drug_2 = str(row["drug_2"]).strip()
                        status.text(f"Processing row {index + 1} of {len(batch)}")
                        try:
                            result = predictor.predict(drug_1, drug_2, top_k=1)
                            top = result["top_prediction"]
                            rows.append({
                                "drug_1": drug_1,
                                "drug_2": drug_2,
                                "interaction_type_id": top["interaction_type_id"],
                                "confidence_percent": top["confidence_percent"],
                                "description": top["description"],
                                "status": "Success",
                            })
                        except Exception as exc:
                            rows.append({
                                "drug_1": drug_1,
                                "drug_2": drug_2,
                                "interaction_type_id": None,
                                "confidence_percent": None,
                                "description": None,
                                "status": f"Error: {exc}",
                            })
                        progress.progress((index + 1) / len(batch))

                    status.text("Batch screening complete")
                    output = pd.DataFrame(rows)
                    st.dataframe(output, use_container_width=True, hide_index=True)
                    csv_data = output.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "Download Results CSV",
                        data=csv_data,
                        file_name="ddi_batch_results.csv",
                        mime="text/csv",
                    )
        except Exception as exc:
            st.error(f"Could not read CSV: {exc}")
