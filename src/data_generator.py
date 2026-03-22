import numpy as np
import pandas as pd
from .config import RAW_DIR, N_CLIENTS, RANDOM_STATE
from .utils import ensure_dir


def generate_messy_raw_data() -> None:
    ensure_dir(RAW_DIR)
    rng = np.random.default_rng(RANDOM_STATE)

    client_ids = np.arange(100000, 100000 + N_CLIENTS)
    regions = ["US", "EMEA", "APAC", "LATAM"]
    client_tiers = ["platinum", "gold", "silver", "bronze"]
    service_models = ["advisory", "execution_only", "hybrid"]

    base_df = pd.DataFrame(
        {
            "client_id": client_ids,
            "region": rng.choice(regions, size=N_CLIENTS, p=[0.45, 0.22, 0.23, 0.10]),
            "client_tier": rng.choice(client_tiers, size=N_CLIENTS, p=[0.15, 0.30, 0.35, 0.20]),
            "service_model": rng.choice(service_models, size=N_CLIENTS, p=[0.4, 0.3, 0.3]),
            "aum_million": np.round(rng.gamma(shape=3.5, scale=6.5, size=N_CLIENTS), 2),
            "monthly_revenue": np.round(rng.gamma(shape=2.8, scale=1800, size=N_CLIENTS), 2),
            "trades_last_90d": rng.poisson(lam=28, size=N_CLIENTS),
            "crm_interactions_last_90d": rng.poisson(lam=8, size=N_CLIENTS),
            "digital_logins_last_90d": rng.poisson(lam=35, size=N_CLIENTS),
            "days_since_last_trade": rng.integers(0, 140, size=N_CLIENTS),
            "days_since_last_interaction": rng.integers(0, 120, size=N_CLIENTS),
            "fee_decline_pct": np.round(rng.normal(loc=4, scale=12, size=N_CLIENTS), 2),
            "portfolio_change_pct": np.round(rng.normal(loc=1, scale=8, size=N_CLIENTS), 2),
            "complaints_last_90d": rng.poisson(lam=0.6, size=N_CLIENTS),
            "products_used": rng.integers(1, 8, size=N_CLIENTS),
        }
    )

    # Create business outcome labels with some realistic signal.
    churn_signal = (
        0.015 * base_df["days_since_last_trade"]
        + 0.02 * base_df["days_since_last_interaction"]
        - 0.05 * base_df["crm_interactions_last_90d"]
        - 0.02 * base_df["trades_last_90d"]
        + 0.06 * base_df["complaints_last_90d"]
        + 0.04 * np.clip(base_df["fee_decline_pct"], 0, None)
        - 0.015 * base_df["products_used"]
    )
    churn_prob = 1 / (1 + np.exp(-(churn_signal - 3.9)))
    base_df["disengaged_next_90d"] = (rng.random(N_CLIENTS) < churn_prob).astype(int)

    revenue_risk_signal = (
        0.018 * base_df["fee_decline_pct"]
        + 0.012 * np.abs(base_df["portfolio_change_pct"])
        + 0.02 * base_df["days_since_last_interaction"]
        - 0.03 * base_df["monthly_revenue"] / 1000
        + 0.04 * base_df["complaints_last_90d"]
    )
    revenue_risk_prob = 1 / (1 + np.exp(-(revenue_risk_signal - 1.3)))
    base_df["revenue_drop_risk"] = (rng.random(N_CLIENTS) < revenue_risk_prob).astype(int)

    # Make raw data messy on purpose.
    messy_df = base_df.copy()

    # Missing values
    for col in ["monthly_revenue", "crm_interactions_last_90d", "client_tier", "service_model", "fee_decline_pct"]:
        idx = rng.choice(messy_df.index, size=int(0.05 * N_CLIENTS), replace=False)
        messy_df.loc[idx, col] = np.nan

    # Duplicates
    duplicate_rows = messy_df.sample(120, random_state=RANDOM_STATE)
    messy_df = pd.concat([messy_df, duplicate_rows], ignore_index=True)

    # Inconsistent text labels
    messy_df.loc[messy_df.sample(90, random_state=RANDOM_STATE + 1).index, "region"] = "usa"
    messy_df.loc[messy_df.sample(70, random_state=RANDOM_STATE + 2).index, "region"] = "Us"
    messy_df.loc[messy_df.sample(80, random_state=RANDOM_STATE + 3).index, "client_tier"] = "Gold "
    messy_df.loc[messy_df.sample(60, random_state=RANDOM_STATE + 4).index, "service_model"] = "EXECUTION_ONLY"

    # Wrong formats as strings
    messy_df["monthly_revenue"] = messy_df["monthly_revenue"].astype(object)
    messy_df["aum_million"] = messy_df["aum_million"].astype(object)
    rev_idx = messy_df.sample(100, random_state=RANDOM_STATE + 5).index
    aum_idx = messy_df.sample(100, random_state=RANDOM_STATE + 6).index
    messy_df.loc[rev_idx, "monthly_revenue"] = "$" + messy_df.loc[rev_idx, "monthly_revenue"].fillna(0).round(2).astype(str)
    messy_df.loc[aum_idx, "aum_million"] = messy_df.loc[aum_idx, "aum_million"].round(2).astype(str) + "M"

    messy_df.to_csv(RAW_DIR / "client_behavior_raw.csv", index=False)


if __name__ == "__main__":
    generate_messy_raw_data()
    print("Messy raw data generated successfully.")
