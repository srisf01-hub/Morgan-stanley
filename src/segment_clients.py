import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from .config import PROCESSED_DIR, ARTIFACTS_DIR, RANDOM_STATE


def run_segmentation() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_DIR / "client_behavior_scored.csv")

    feature_cols = [
        "aum_million",
        "monthly_revenue",
        "trades_last_90d",
        "crm_interactions_last_90d",
        "digital_logins_last_90d",
        "days_since_last_trade",
        "days_since_last_interaction",
        "fee_decline_pct",
        "portfolio_change_pct",
        "products_used",
        "engagement_gap_score",
        "disengagement_probability",
    ]

    X = df[feature_cols]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)

    kmeans = KMeans(n_clusters=4, random_state=RANDOM_STATE, n_init=20)
    clusters = kmeans.fit_predict(X_scaled)

    df["segment_id"] = clusters
    df["pca_1"] = X_pca[:, 0]
    df["pca_2"] = X_pca[:, 1]

    segment_name_map = {
        0: "High Value Stable",
        1: "High Risk Revenue Decline",
        2: "Digital Low Touch",
        3: "Growth Potential",
    }
    df["segment_name"] = df["segment_id"].map(segment_name_map)
    df.to_csv(PROCESSED_DIR / "client_behavior_segmented.csv", index=False)
    return df


if __name__ == "__main__":
    df = run_segmentation()
    print(df[["client_id", "segment_id", "segment_name"]].head())
