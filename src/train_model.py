import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .config import PROCESSED_DIR, ARTIFACTS_DIR, RANDOM_STATE
from .utils import ensure_dir, save_json


def train_prediction_model() -> dict:
    ensure_dir(ARTIFACTS_DIR)
    df = pd.read_csv(PROCESSED_DIR / "client_behavior_features.csv")

    target = "disengaged_next_90d"
    feature_cols = [
        col for col in df.columns if col not in ["disengaged_next_90d", "revenue_drop_risk"]
    ]
    X = df[feature_cols]
    y = df[target]

    categorical_features = ["region", "client_tier", "service_model"]
    numeric_features = [col for col in feature_cols if col not in categorical_features]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    baseline_model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    baseline_model.fit(X_train, y_train)
    baseline_pred = baseline_model.predict(X_test)
    baseline_prob = baseline_model.predict_proba(X_test)[:, 1]

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=2, class_weight="balanced", random_state=RANDOM_STATE)),
        ]
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]

    results = {
        "baseline_logistic_regression": {
            "accuracy": round(float(accuracy_score(y_test, baseline_pred)), 4),
            "precision": round(float(precision_score(y_test, baseline_pred)), 4),
            "recall": round(float(recall_score(y_test, baseline_pred)), 4),
            "f1": round(float(f1_score(y_test, baseline_pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, baseline_prob)), 4),
        },
        "random_forest_final_model": {
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "precision": round(float(precision_score(y_test, pred)), 4),
            "recall": round(float(recall_score(y_test, pred)), 4),
            "f1": round(float(f1_score(y_test, pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, prob)), 4),
        },
    }

    scored_df = df.copy()
    scored_df["disengagement_probability"] = model.predict_proba(X)[:, 1]
    scored_df["predicted_disengagement_flag"] = (scored_df["disengagement_probability"] >= 0.50).astype(int)
    scored_df.to_csv(PROCESSED_DIR / "client_behavior_scored.csv", index=False)

    joblib.dump(model, ARTIFACTS_DIR / "disengagement_model.joblib")
    save_json(results, ARTIFACTS_DIR / "model_metrics.json")

    return results


if __name__ == "__main__":
    metrics = train_prediction_model()
    print(metrics)
