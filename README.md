# Fraud Detection System

[![CI/CD Pipeline](https://github.com/zaidiakram/fraud_detection_system/actions/workflows/ci.yml/badge.svg)](https://github.com/zaidiakram/fraud_detection_system/actions/workflows/ci.yml)
[![Docker Hub](https://img.shields.io/badge/Docker%20Hub-dockzen001%2Ffraud--app-2496ED?logo=docker&logoColor=white)](https://hub.docker.com/r/dockzen001/fraud-app)

A machine learning app that detects fraudulent credit card transactions using **LightGBM** and a **Streamlit** web interface. It is containerized with **Docker** and has a **GitHub Actions** pipeline that tests the code and publishes the image to Docker Hub.

## 🚀 Live App

[Open the Fraud Detection App](https://fraud-risk-system.streamlit.app/)

## Features

- Predicts whether a transaction is fraudulent and shows a risk score.
- Handles categorical and numerical features.
- Uses the distance between customer and merchant as a key feature.
- Balances the training data with SMOTE.
- Simple Streamlit interface.

## Tech Stack

| Area | Tools |
|---|---|
| Language | Python 3.12 |
| ML | LightGBM, Scikit-learn, SMOTE, Pandas, NumPy |
| App | Streamlit |
| DevOps | Docker, Docker Hub, GitHub Actions, pytest |

## Project Structure

```
.
├── app.py                      # Streamlit app
├── app.ipynb                   # Jupyter notebook
├── fraud_detection_model.jb    # trained LightGBM model
├── label_encoders.jb           # saved label encoders
├── tests/test_model.py         # pytest check for the model
├── Dockerfile
├── requirements.txt
└── .github/workflows/ci.yml    # CI/CD pipeline
```

The training dataset is not included in this repository because of its size.

## Run with Docker

```bash
docker pull dockzen001/fraud-app:latest
docker run -d --name fraud-app -p 8501:8501 dockzen001/fraud-app:latest
```

Open http://localhost:8501

## Run without Docker

```bash
git clone https://github.com/zaidiakram/fraud_detection_system
cd fraud_detection_system
pip install -r requirements.txt
streamlit run app.py
```

## CI/CD Pipeline

```mermaid
flowchart LR
    A["git push to main"] --> B["GitHub Actions"]
    B --> C["pytest"]
    C --> D["docker build"]
    D --> E["Docker Hub<br/>dockzen001/fraud-app"]
    E --> F["docker pull + run<br/>Streamlit app on port 8501"]
```

- On every push and pull request: install dependencies, run `pytest`, build the Docker image.
- On push to `main`, after the tests pass: log in to Docker Hub using GitHub Secrets and push the `latest` tag and a commit-SHA tag.

## Tests

```bash
pip install pytest
pytest
```

The test loads the model and checks that it returns a probability between 0 and 1.

## ML Workflow

1. **Data preprocessing:** handle datetime, encode categorical features, create new features.
2. **Analysis and balancing:** EDA and SMOTE for class imbalance.
3. **Model training:** LightGBM classifier.
4. **Evaluation:** classification report, ROC-AUC, feature importance.
5. **Deployment:** Streamlit app for predictions.

## Planned

- Deploy the container to a Linux server on AWS EC2.
- Real-time transaction integration and advanced models (XGBoost, neural networks).