"""
Waterborne outbreak predictor - backend.
Loads best_classifier.pkl (the XGBClassifier saved at the end of SIH.ipynb)
and serves the website + a /api/predict endpoint.

Run:  python app.py   ->  http://127.0.0.1:5000
"""
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request, render_template

BASE = Path(__file__).parent
app = Flask(__name__)

with open(BASE / "best_classifier.pkl", "rb") as f:
    model = pickle.load(f)

# Same column order as x_train in the notebook (after dropping outbreak and
# Confirmed_Waterborne_Cases, and renaming Humidity_% -> Humidity_).
FEATURES = [
    "Coliform_Presence", "Turbidity_NTU", "Nitrate_mg_L", "Ammonia_mg_L",
    "pH", "Temperature_C", "Humidity_",
]

# Same clipping limits the notebook applied before training.
LIMITS = {
    "pH": (6.0, 9.0),
    "Nitrate_mg_L": (0.0, 50.0),
    "Ammonia_mg_L": (0.0, 5.0),
    "Turbidity_NTU": (0.0, 100.0),
    "Temperature_C": (0.0, 40.0),
    "Humidity_": (10.0, 100.0),
}


@app.get("/")
def index():
    return render_template('index.html')


@app.get("/api/health")
def health():
    return jsonify(status="ok", features=FEATURES)


@app.post("/api/predict")
def predict():
    data = request.get_json(silent=True) or {}
    missing = [k for k in FEATURES if k not in data]
    if missing:
        return jsonify(error=f"Missing fields: {', '.join(missing)}"), 400
    try:
        row = {k: float(data[k]) for k in FEATURES}
    except (TypeError, ValueError):
        return jsonify(error="All fields must be numbers."), 400
    if row["Coliform_Presence"] not in (0.0, 1.0):
        return jsonify(error="Coliform_Presence must be 0 or 1."), 400

    for col, (lo, hi) in LIMITS.items():
        row[col] = min(max(row[col], lo), hi)

    X = pd.DataFrame([row], columns=FEATURES)
    prob = float(model.predict_proba(X)[0][1])
    label = int(model.predict(X)[0])
    return jsonify(outbreak=label, probability=prob, used_values=row)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
