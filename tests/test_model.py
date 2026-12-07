import joblib
import pandas as pd


def test_model_returns_probability():
    model = joblib.load("fraud_detection_model.jb")
    enc = joblib.load("label_encoders.jb")
    row = pd.DataFrame([{
        "category": enc["category"].classes_[0], "amt": 50.0, "cc_num": 123456,
        "hour": 12, "day": 15, "month": 6, "gender": "F", "distance": 5.0,
    }])
    for col in ["category", "gender"]:
        row[col] = enc[col].transform(row[col])
    prob = model.predict_proba(row)[0][1]
    assert 0.0 <= prob <= 1.0