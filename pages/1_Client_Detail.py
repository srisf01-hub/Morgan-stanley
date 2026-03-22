from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "processed" / "client_behavior_final.csv"

st.set_page_config(page_title="Client Detail", layout="wide")
st.title("Client Detail")

if not DATA_PATH.exists():
    st.warning("Run the pipeline first with: python run_pipeline.py")
    st.stop()


df = pd.read_csv(DATA_PATH)
client_id = st.selectbox("Select client", options=df["client_id"].astype(int).tolist())
row = df[df["client_id"] == client_id].iloc[0]

left, right = st.columns(2)
with left:
    st.subheader("Client Snapshot")
    st.write(row[[
        "client_id",
        "region",
        "client_tier",
        "service_model",
        "monthly_revenue",
        "aum_million",
        "trades_last_90d",
        "crm_interactions_last_90d",
        "digital_logins_last_90d",
        "segment_name",
        "anomaly_flag",
    ]])

with right:
    st.subheader("Risk and Action")
    st.metric("Disengagement Probability", f"{row['disengagement_probability']:.2%}")
    st.metric("Revenue Risk", int(row["revenue_drop_risk"]))
    st.metric("Priority Score", f"{row['priority_score']:.2f}")

chart_df = pd.DataFrame(
    {
        "metric": [
            "Days Since Last Trade",
            "Days Since Last Interaction",
            "Complaints",
            "Products Used",
            "Engagement Gap Score",
        ],
        "value": [
            row["days_since_last_trade"],
            row["days_since_last_interaction"],
            row["complaints_last_90d"],
            row["products_used"],
            row["engagement_gap_score"],
        ],
    }
)

fig = px.bar(chart_df, x="metric", y="value", title="Client Behavior Metrics")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Suggested Business Action")
if row["priority_score"] >= 0.75:
    st.error("Immediate RM outreach. Review revenue trend and recent interaction gap.")
elif row["priority_score"] >= 0.55:
    st.warning("Add to weekly watchlist. Plan proactive retention call.")
else:
    st.success("Client is relatively stable. Continue normal monitoring.")
