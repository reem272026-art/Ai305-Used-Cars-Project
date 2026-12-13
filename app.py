"""AI305 Project - Task 4: Flask app serving the best regression and classification models.

Routes
  GET  /                    health check and the input fields each route expects
  POST /predict/price       best regression model (Random Forest) -> price in SAR
  POST /predict/gear_type   best classification model (Random Forest) -> Automatic / Manual
  POST /predict/options     second classification target (Random Forest) -> Full / Semi Full / Standard

Each POST route accepts one car as a JSON object, or several cars as a JSON list.
"""
import logging
import os
import time

import __main__
import joblib
import pandas as pd
from flask import Flask, jsonify, request

from preprocessing import clean_df, encode_regression

# The classification pipelines were pickled from a notebook, where clean_df lived in __main__.
__main__.clean_df = clean_df

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("car-api")

MODEL_DIR = os.environ.get("MODEL_DIR", "models")

log.info("Loading models from %s ...", MODEL_DIR)
reg_artifact = joblib.load(os.path.join(MODEL_DIR, "regression_price.joblib"))
classifiers = {
    "gear_type": joblib.load(os.path.join(MODEL_DIR, "classifier_Gear_Type.joblib")),
    "options": joblib.load(os.path.join(MODEL_DIR, "classifier_Options.joblib")),
}
log.info("Models loaded: regression=%s | classifiers=%s",
         reg_artifact["model_name"], list(classifiers))

REG_FIELDS = reg_artifact["features"]  # 11 descriptive features (Task 2)
CLS_FIELDS = {                         # all other columns of the dataset (Task 3)
    "gear_type": ["Make", "Type", "Year", "Origin", "Color", "Options", "Engine_Size",
                  "Fuel_Type", "Mileage", "Region", "Price", "Negotiable"],
    "options": ["Make", "Type", "Year", "Origin", "Color", "Engine_Size", "Fuel_Type",
                "Gear_Type", "Mileage", "Region", "Price", "Negotiable"],
}
NUMERIC = {"Year", "Engine_Size", "Mileage", "Price"}

app = Flask(__name__)


def read_cars(required):
    """Read the JSON body into a DataFrame and check that every required field is there."""
    body = request.get_json(silent=True)
    if body is None:
        return None, "Request body must be JSON (Content-Type: application/json)."
    rows = body if isinstance(body, list) else [body]
    if not rows or not all(isinstance(r, dict) for r in rows):
        return None, "Send one car as a JSON object or a list of JSON objects."
    for i, r in enumerate(rows):
        missing = [f for f in required if f not in r]
        if missing:
            return None, f"Car {i}: missing fields {missing}"
    df = pd.DataFrame(rows)
    for col in NUMERIC & set(df.columns):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    bad = [c for c in NUMERIC & set(required) if df[c].isna().any() and c != "Price"]
    if bad:
        return None, f"Fields {bad} must be numbers."
    return df, None


@app.get("/")
def home():
    return jsonify({
        "status": "ok",
        "routes": {
            "POST /predict/price": {"model": reg_artifact["model_name"], "fields": REG_FIELDS},
            "POST /predict/gear_type": {"model": "Random Forest", "fields": CLS_FIELDS["gear_type"]},
            "POST /predict/options": {"model": "Random Forest", "fields": CLS_FIELDS["options"]},
        },
    })


@app.post("/predict/price")
def predict_price():
    start = time.time()
    df, error = read_cars(REG_FIELDS)
    if error:
        log.warning("/predict/price bad request: %s", error)
        return jsonify({"error": error}), 400
    pred = reg_artifact["model"].predict(encode_regression(df, reg_artifact)) * reg_artifact["unit"]
    results = [{"predicted_price_SAR": round(float(p))} for p in pred]
    log.info("/predict/price n=%d input=%s output=%s (%.0f ms)", len(df),
             df[["Make", "Type", "Year"]].to_dict("records"), results, (time.time() - start) * 1000)
    return jsonify(results[0] if len(results) == 1 else results)


@app.post("/predict/<target>")
def predict_class(target):
    if target not in classifiers:
        return jsonify({"error": f"Unknown target '{target}'. Use one of {list(classifiers)}."}), 404
    start = time.time()
    df, error = read_cars(CLS_FIELDS[target])
    if error:
        log.warning("/predict/%s bad request: %s", target, error)
        return jsonify({"error": error}), 400
    model = classifiers[target]
    labels = model.predict(df)
    probs = model.predict_proba(df)
    results = [{"prediction": str(lab),
                "probabilities": {str(c): round(float(p), 3) for c, p in zip(model.classes_, row)}}
               for lab, row in zip(labels, probs)]
    log.info("/predict/%s n=%d input=%s output=%s (%.0f ms)", target, len(df),
             df[["Make", "Type", "Year"]].to_dict("records"),
             [r["prediction"] for r in results], (time.time() - start) * 1000)
    return jsonify(results[0] if len(results) == 1 else results)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
