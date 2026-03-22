import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from .config import PROCESSED_DIR, RANDOM_STATE


def run_anomaly_detection() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_DIR / "client_behavior_segmented.csv")

    feature_cols = [
        "monthly_revenue",
        "trades_last_90d",
        "crm_interactions_last_90d",
        "days_since_last_trade",
        "fee_decline_pct",
        "portfolio_change_pct",
        "disengagement_probability",
    ]
    X = df[feature_cols]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    anomaly_model = IsolationForest(
        n_estimators=200,
        contamination=0.05,
        random_state=RANDOM_STATE,
    )
    raw_flag = anomaly_model.fit_predict(X_scaled)
    raw_score = anomaly_model.decision_function(X_scaled)

    df["anomaly_flag"] = (raw_flag == -1).astype(int)
    df["anomaly_score"] = raw_score

    # simple business priority score
    df["priority_score"] = (
        0.45 * df["disengagement_probability"]
        + 0.25 * df["revenue_drop_risk"]
        + 0.15 * df["anomaly_flag"]
        + 0.15 * df["high_value_client"]
    )

    df = df.sort_values("priority_score", ascending=False)
    df.to_csv(PROCESSED_DIR / "client_behavior_final.csv", index=False)
    return df


if __name__ == "__main__":
    df = run_anomaly_detection()
    print(df.head())
