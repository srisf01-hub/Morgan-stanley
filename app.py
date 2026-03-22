import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "processed" / "client_behavior_final.csv"
METRICS_PATH = BASE_DIR / "artifacts" / "model_metrics.json"
FEATURE_PATH = BASE_DIR / "artifacts" / "feature_importance.csv"

st.set_page_config(page_title="Client Behavior Intelligence", layout="wide")
st.title("Morgan Stanley Client Behavior Intelligence & Revenue Protection Platform")
st.caption("Demo UI built with synthetic data")

if not DATA_PATH.exists():
    st.warning("Data files do not exist yet. Run: python run_pipeline.py")
    st.stop()

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_data
def load_metrics():
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

@st.cache_data
def load_feature_importance():
    return pd.read_csv(FEATURE_PATH)


df = load_data()
metrics = load_metrics()
importance_df = load_feature_importance()

st.subheader("1. Business Overview")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Clients", f"{len(df):,}")
col2.metric("Predicted High Risk", f"{int(df['predicted_disengagement_flag'].sum()):,}")
col3.metric("Anomaly Clients", f"{int(df['anomaly_flag'].sum()):,}")
col4.metric("High Value Clients", f"{int(df['high_value_client'].sum()):,}")

st.subheader("2. Model Performance")
perf_df = pd.DataFrame(metrics).T.reset_index().rename(columns={"index": "model"})
st.dataframe(perf_df, use_container_width=True)

st.subheader("3. Risk Distribution")
fig_risk = px.histogram(df, x="disengagement_probability", nbins=30, title="Disengagement Probability Distribution")
st.plotly_chart(fig_risk, use_container_width=True)

st.subheader("4. Segment View")
segment_counts = df.groupby("segment_name", as_index=False).size().rename(columns={"size": "client_count"})
fig_seg = px.bar(segment_counts, x="segment_name", y="client_count", title="Clients by Segment")
st.plotly_chart(fig_seg, use_container_width=True)

st.subheader("5. PCA Client Map")
fig_pca = px.scatter(
    df,
    x="pca_1",
    y="pca_2",
    color="segment_name",
    hover_data=["client_id", "monthly_revenue", "disengagement_probability", "anomaly_flag"],
    title="Client Segmentation Map",
)
st.plotly_chart(fig_pca, use_container_width=True)

st.subheader("6. Top Features")
st.dataframe(importance_df.head(15), use_container_width=True)

st.subheader("7. Action List")
min_prob = st.slider("Minimum disengagement probability", 0.0, 1.0, 0.5, 0.05)
show_high_value_only = st.checkbox("Show only high value clients", value=False)

filtered = df[df["disengagement_probability"] >= min_prob].copy()
if show_high_value_only:
    filtered = filtered[filtered["high_value_client"] == 1]

show_cols = [
    "client_id",
    "region",
    "client_tier",
    "monthly_revenue",
    "aum_million",
    "segment_name",
    "disengagement_probability",
    "revenue_drop_risk",
    "anomaly_flag",
    "priority_score",
]
st.dataframe(filtered[show_cols].head(100), use_container_width=True)
