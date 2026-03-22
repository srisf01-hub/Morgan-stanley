import pandas as pd
from .config import PROCESSED_DIR


def build_features() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_DIR / "client_behavior_clean.csv")

    df["engagement_gap_score"] = (
        df["days_since_last_trade"] * 0.55 + df["days_since_last_interaction"] * 0.45
    )
    df["interaction_to_trade_ratio"] = df["crm_interactions_last_90d"] / (df["trades_last_90d"] + 1)
    df["digital_engagement_ratio"] = df["digital_logins_last_90d"] / (df["crm_interactions_last_90d"] + 1)
    df["revenue_per_product"] = df["monthly_revenue"] / (df["products_used"] + 1)
    df["complaint_intensity"] = df["complaints_last_90d"] / (df["crm_interactions_last_90d"] + 1)
    df["activity_drop_flag"] = (
        (df["days_since_last_trade"] > 60) & (df["trades_last_90d"] < 10)
    ).astype(int)
    df["high_value_client"] = (
        (df["aum_million"] > df["aum_million"].quantile(0.75)) | (df["monthly_revenue"] > df["monthly_revenue"].quantile(0.75))
    ).astype(int)

    df.to_csv(PROCESSED_DIR / "client_behavior_features.csv", index=False)
    return df


if __name__ == "__main__":
    build_features()
    print("Features created successfully.")
