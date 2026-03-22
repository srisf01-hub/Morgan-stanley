from src.data_generator import generate_messy_raw_data
from src.preprocess import clean_raw_data
from src.feature_engineering import build_features
from src.train_model import train_prediction_model
from src.evaluate_model import save_feature_importance
from src.segment_clients import run_segmentation
from src.anomaly_detection import run_anomaly_detection


def main():
    print("Step 1: generating messy raw data...")
    generate_messy_raw_data()

    print("Step 2: cleaning raw data...")
    clean_raw_data()

    print("Step 3: building features...")
    build_features()

    print("Step 4: training prediction model...")
    metrics = train_prediction_model()
    print(metrics)

    print("Step 5: saving feature importance...")
    save_feature_importance()

    print("Step 6: client segmentation...")
    run_segmentation()

    print("Step 7: anomaly detection...")
    run_anomaly_detection()

    print("Done. Open the UI with: streamlit run app.py")


if __name__ == "__main__":
    main()
