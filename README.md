# Morgan Stanley Client Behavior Intelligence & Revenue Protection Platform

This is a complete end to end demo project you can upload to GitHub and run locally.

## What this project simulates
A behavioral intelligence platform for an investment bank / wealth management business. The goal is to detect client disengagement early, protect revenue, segment clients, and surface abnormal behavior before silent churn happens.

This demo is inspired by the Morgan Stanley project description in your uploaded RUC document and resume, which describe a platform built to predict client disengagement, detect abnormal behavior, and protect high value accounts using behavioral features, segmentation, anomaly detection, and BI dashboards. See the Morgan Stanley project description in the RUC document fileciteturn0file0L145-L178 and the resume bullets on disengagement prediction, segmentation, abnormal activity detection, and revenue protection fileciteturn0file1L11-L15.

## Business problem
Traditional dashboards were reactive. Teams could see what already happened, but they could not predict which clients were about to disengage or where revenue was at risk. Data also came from multiple systems and was messy: missing values, duplicates, different date formats, inconsistent categorical labels, and no single client level view. The business needed a system that could:
- predict disengagement early
- identify revenue risk
- segment clients for targeted action
- detect abnormal behavior
- give relationship managers a simple interface to act on the results

## Project flow
1. Generate synthetic messy raw data
2. Clean and standardize data
3. Build analytics features
4. Train prediction model
5. Evaluate the model
6. Train segmentation and anomaly models
7. Save outputs and artifacts
8. Open a Streamlit UI to explore results

## Project structure
```
morgan_stanley_client_behavior_project/
├── app.py
├── requirements.txt
├── README.md
├── run_pipeline.py
├── data/
│   ├── raw/
│   └── processed/
├── artifacts/
├── src/
│   ├── config.py
│   ├── data_generator.py
│   ├── preprocess.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── segment_clients.py
│   ├── anomaly_detection.py
│   └── utils.py
└── pages/
    └── 1_Client_Detail.py
```

## Setup
```bash
python -m venv .venv
source .venv/bin/activate   # mac/linux
# .venv\Scripts\activate   # windows
pip install -r requirements.txt
```

## Run the full project
```bash
python run_pipeline.py
streamlit run app.py
```

## What you will see
- model performance metrics
- top feature importances
- client churn risk and revenue risk predictions
- segmentation labels
- anomaly flags
- simple front end to inspect any client

## Interview summary you can say
I worked on a client behavior intelligence and revenue protection project. The business problem was that traditional dashboards were reactive and could not identify client disengagement or revenue risk early enough. I built an end to end analytics workflow that cleaned messy multi source client data, engineered behavioral and financial features, trained a predictive model for disengagement risk, segmented clients using clustering, and added anomaly detection to reduce noise. The outputs were delivered through a dashboard so relationship managers could focus on high value at risk clients. The result was faster proactive outreach, better targeting, and stronger revenue protection.

## Important note
This repository uses synthetic data and demo logic. It is safe to publish because it does not contain Morgan Stanley proprietary data or internal code.
