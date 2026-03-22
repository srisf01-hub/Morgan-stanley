import pandas as pd
from .config import RAW_DIR, PROCESSED_DIR
from .utils import ensure_dir


REGION_MAP = {
    "usa": "US",
    "Us": "US",
    "US": "US",
    "EMEA": "EMEA",
    "APAC": "APAC",
    "LATAM": "LATAM",
}


def _clean_money(value):
    if pd.isna(value):
        return pd.NA
    text = str(value).replace("$", "").replace(",", "").replace("M", "")
    try:
        return float(text)
    except ValueError:
        return pd.NA


def clean_raw_data() -> pd.DataFrame:
    ensure_dir(PROCESSED_DIR)
    df = pd.read_csv(RAW_DIR / "client_behavior_raw.csv")

    # remove exact duplicates
    df = df.drop_duplicates()

    # standardize strings
    df["region"] = df["region"].map(REGION_MAP).fillna(df["region"])
    df["client_tier"] = df["client_tier"].astype("string").str.strip().str.lower()
    df["service_model"] = df["service_model"].astype("string").str.strip().str.lower()

    # convert messy numeric fields
    df["monthly_revenue"] = df["monthly_revenue"].apply(_clean_money)
    df["aum_million"] = df["aum_million"].apply(_clean_money)

    numeric_cols = [
        "aum_million",
        "monthly_revenue",
        "trades_last_90d",
        "crm_interactions_last_90d",
        "digital_logins_last_90d",
        "days_since_last_trade",
        "days_since_last_interaction",
        "fee_decline_pct",
        "portfolio_change_pct",
        "complaints_last_90d",
        "products_used",
        "disengaged_next_90d",
        "revenue_drop_risk",
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # missing value handling
    for col in ["monthly_revenue", "crm_interactions_last_90d", "fee_decline_pct", "aum_million"]:
        df[col] = df[col].fillna(df[col].median())

    df["client_tier"] = df["client_tier"].fillna("unknown")
    df["service_model"] = df["service_model"].fillna("unknown")

    # keep last record per client in case duplicates remain by business key
    df = df.sort_values("client_id").drop_duplicates(subset=["client_id"], keep="last")

    df.to_csv(PROCESSED_DIR / "client_behavior_clean.csv", index=False)
    return df


if __name__ == "__main__":
    clean_raw_data()
    print("Raw data cleaned successfully.")
