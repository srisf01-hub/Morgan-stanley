import pandas as pd
import joblib
from .config import PROCESSED_DIR, ARTIFACTS_DIR


def save_feature_importance() -> pd.DataFrame:
    model_pipeline = joblib.load(ARTIFACTS_DIR / "disengagement_model.joblib")
    preprocessor = model_pipeline.named_steps["preprocessor"]
    model = model_pipeline.named_steps["model"]

    feature_names = preprocessor.get_feature_names_out()
    importances = model.feature_importances_
    importance_df = pd.DataFrame(
        {"feature": feature_names, "importance": importances}
    ).sort_values("importance", ascending=False)

    importance_df.to_csv(ARTIFACTS_DIR / "feature_importance.csv", index=False)
    return importance_df


if __name__ == "__main__":
    df = save_feature_importance()
    print(df.head(10))
