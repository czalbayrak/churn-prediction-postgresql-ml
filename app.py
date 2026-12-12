"""
STEP 4 - Displaying the model outputs in the system
All data is read directly from PostgreSQL.

Usage:  streamlit run app.py
"""
import pandas as pd
import streamlit as st
from sqlalchemy import text

from db import get_engine

st.set_page_config(page_title="Churn Prediction Dashboard", layout="wide")
engine = get_engine()


def q(sql, **params):
    with engine.connect() as conn:
        return pd.read_sql(text(sql), conn, params=params)


st.title("Customer Churn Prediction Dashboard")
st.caption("PostgreSQL + scikit-learn | All data on this page is read from the database")

runs = q("SELECT * FROM model_runs ORDER BY run_id DESC")
if runs.empty:
    st.warning("No model has been trained yet. Run `python train.py` first.")
    st.stop()

labels = {f"#{r.run_id} - {r.model_name} ({r.trained_at:%Y-%m-%d %H:%M})": r.run_id
          for r in runs.itertuples()}
run_id = labels[st.sidebar.selectbox("Model run", list(labels))]
run = runs[runs.run_id == run_id].iloc[0]

# --- Metrics ---
st.subheader(f"Model performance: {run.model_name}")
cols = st.columns(5)
for col, (label, key) in zip(cols, [("Accuracy", "accuracy"), ("Precision", "precision_score"),
                                    ("Recall", "recall"), ("F1-score", "f1_score"),
                                    ("ROC-AUC", "roc_auc")]):
    col.metric(label, f"{float(run[key]):.3f}")
st.caption(f"Train: {run.train_size} | Test: {run.test_size} | "
           f"DB fetch: {float(run.fetch_time_ms):.0f} ms | Training: {float(run.train_time_ms):.0f} ms")

# --- Model comparison ---
with st.expander("Compare all model runs"):
    st.dataframe(runs[["run_id", "model_name", "accuracy", "precision_score", "recall",
                       "f1_score", "roc_auc", "trained_at"]], hide_index=True)

left, right = st.columns(2)

# --- Risk distribution ---
with left:
    st.subheader("Risk level distribution")
    risk = q("""
        SELECT risk_level, COUNT(*) AS customers
        FROM predictions WHERE run_id = :r GROUP BY risk_level
    """, r=int(run_id)).set_index("risk_level").reindex(["low", "medium", "high"]).fillna(0)
    st.bar_chart(risk)

# --- Feature importance ---
with right:
    st.subheader("Most important features")
    fi = pd.Series(run.feature_importance).sort_values()
    st.bar_chart(fi, horizontal=True)

# --- Highest-risk customers ---
st.subheader("Highest-risk customers")
n = st.slider("Number of customers", 5, 100, 20)
top = q("""
    SELECT p.customer_id, p.churn_probability, p.risk_level, c.contract, c.tenure,
           c.monthly_charges, c.internet_service, c.payment_method, c.churn AS actual_churn
    FROM predictions p JOIN customers c ON c.customer_id = p.customer_id
    WHERE p.run_id = :r
    ORDER BY p.churn_probability DESC
    LIMIT :n
""", r=int(run_id), n=n)
st.dataframe(top, hide_index=True, use_container_width=True)

# --- Customer lookup ---
st.subheader("Customer lookup")
cid = st.text_input("Customer ID (e.g. 7590-VHVEG)")
if cid:
    one = q("""
        SELECT c.*, p.churn_probability, p.predicted_churn, p.risk_level, p.is_test
        FROM customers c JOIN predictions p ON p.customer_id = c.customer_id
        WHERE c.customer_id = :cid AND p.run_id = :r
    """, cid=cid.strip(), r=int(run_id))
    if one.empty:
        st.error("Customer not found.")
    else:
        row = one.iloc[0]
        st.metric("Churn probability", f"{float(row.churn_probability):.1%}", row.risk_level.upper())
        st.dataframe(one.T.rename(columns={0: "value"}), use_container_width=True)

# --- Benchmark ---
bench = q("""
    SELECT DISTINCT ON (test_name, storage_type) test_name, storage_type, median_ms
    FROM benchmark_results ORDER BY test_name, storage_type, measured_at DESC
""")
if not bench.empty:
    st.subheader("Relational table vs JSONB - query times (ms, median)")
    st.bar_chart(bench.pivot(index="test_name", columns="storage_type", values="median_ms"))
