"""
app.py — Churn Prediction API (Flask)
======================================
This is your PROJECT UNIQUENESS feature.
A working REST API that predicts customer churn probability.

WHY THIS IS POWERFUL FOR INTERVIEWS:
  "I didn't just analyse churn — I built an API so the sales team
   can check any customer's churn risk in real time, right from
   their CRM system."

HOW TO RUN:
    cd api/
    pip install flask scikit-learn pandas numpy
    python app.py

    Then open: http://127.0.0.1:5000

ENDPOINTS:
    GET  /              → API info page
    GET  /health        → health check
    POST /predict       → predict churn for one customer
    POST /predict/batch → predict for multiple customers

EXAMPLE (using curl or Postman):
    curl -X POST http://127.0.0.1:5000/predict \\
      -H "Content-Type: application/json" \\
      -d '{
        "tenure": 5,
        "Contract": "Month-to-month",
        "MonthlyCharges": 85.5,
        "InternetService": "Fiber optic",
        "PaymentMethod": "Electronic check",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "PhoneService": "Yes",
        "OnlineSecurity": "No",
        "TechSupport": "No"
      }'
"""

import os
import sys
import json
import logging
import numpy as np
import pandas as pd

from flask import Flask, request, jsonify
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

# ── Logging ──────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

app = Flask(__name__)

# ── Paths ─────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
CLEAN_CSV = os.path.join(BASE_DIR, "..", "data", "cleaned_churn_data.csv")

# ── Global model objects ───────────────────────────────────────
MODEL       = None
ENCODERS    = {}
FEATURE_COLS = None


# ═══════════════════════════════════════════════════════════════
# MODEL TRAINING (runs once at startup)
# ═══════════════════════════════════════════════════════════════

def train_model():
    """
    Load cleaned data and train the Logistic Regression model.
    Called once when the Flask app starts.
    """
    global MODEL, ENCODERS, FEATURE_COLS

    log.info("Loading training data from: %s", CLEAN_CSV)

    if not os.path.exists(CLEAN_CSV):
        log.error("❌ cleaned_churn_data.csv not found!")
        log.error("   Run: cd python && python churn_analysis.py  first.")
        sys.exit(1)

    df = pd.read_csv(CLEAN_CSV)

    cat_cols = ["gender", "Partner", "Dependents", "PhoneService",
                "MultipleLines", "InternetService", "OnlineSecurity",
                "OnlineBackup", "DeviceProtection", "TechSupport",
                "StreamingTV", "StreamingMovies", "Contract",
                "PaperlessBilling", "PaymentMethod"]
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges",
                "SeniorCitizen", "Service_Count"]

    FEATURE_COLS = cat_cols + num_cols

    # Encode categoricals
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        ENCODERS[col] = le

    X = df[FEATURE_COLS]
    y = df["Churn_Binary"]

    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2,
                                              random_state=42, stratify=y)

    MODEL = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=1000, random_state=42,
                                  class_weight="balanced"))
    ])
    MODEL.fit(X_train, y_train)
    log.info("✅ Model trained and ready.")


def preprocess_input(data: dict) -> pd.DataFrame:
    """
    Convert raw API input dict into a model-ready DataFrame.
    Handles encoding of categorical columns.

    Parameters
    ----------
    data : dict
        Raw JSON input from the API request.

    Returns
    -------
    pd.DataFrame  (1 row, model-ready)
    """
    # Defaults for optional fields
    defaults = {
        "gender": "Male", "Partner": "No", "Dependents": "No",
        "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "DSL", "OnlineSecurity": "No",
        "OnlineBackup": "No", "DeviceProtection": "No",
        "TechSupport": "No", "StreamingTV": "No",
        "StreamingMovies": "No", "PaperlessBilling": "Yes",
        "TotalCharges": None, "Service_Count": None
    }
    defaults.update(data)

    # Auto-calculate TotalCharges if not provided
    if defaults["TotalCharges"] is None:
        defaults["TotalCharges"] = float(defaults.get("tenure", 1)) * \
                                   float(defaults.get("MonthlyCharges", 50))

    # Auto-calculate Service_Count
    if defaults["Service_Count"] is None:
        service_cols = ["PhoneService", "InternetService", "OnlineSecurity",
                        "OnlineBackup", "DeviceProtection", "TechSupport"]
        defaults["Service_Count"] = sum(
            1 for c in service_cols
            if str(defaults.get(c, "No")) in ["Yes", "DSL", "Fiber optic"]
        )

    row = pd.DataFrame([defaults])

    # Encode each categorical using saved LabelEncoder
    for col, le in ENCODERS.items():
        val = str(row[col].iloc[0])
        if val in le.classes_:
            row[col] = le.transform([val])[0]
        else:
            # Unseen category → use most frequent class (index 0)
            row[col] = 0

    return row[FEATURE_COLS].astype(float)


def interpret_risk(prob: float) -> dict:
    """Return risk label and recommended action based on probability."""
    if prob >= 0.70:
        return {
            "risk_level":  "🔴 CRITICAL",
            "priority":    "Immediate action required",
            "action":      "Call customer within 24 hours. Offer 20% discount or contract upgrade.",
            "est_save":    "High — prevent $700–$1,300 lifetime revenue loss"
        }
    elif prob >= 0.45:
        return {
            "risk_level":  "🟠 HIGH",
            "priority":    "Act within this week",
            "action":      "Send retention email. Offer loyalty reward or plan upgrade.",
            "est_save":    "Medium — prevent $400–$800 lifetime revenue loss"
        }
    elif prob >= 0.25:
        return {
            "risk_level":  "🟡 MEDIUM",
            "priority":    "Monitor closely",
            "action":      "Enroll in loyalty program. Send satisfaction survey.",
            "est_save":    "Low-Medium — proactive retention saves future risk"
        }
    else:
        return {
            "risk_level":  "🟢 LOW",
            "priority":    "Routine engagement",
            "action":      "Standard communication. Consider upsell opportunity.",
            "est_save":    "Minimal — customer is stable"
        }


# ═══════════════════════════════════════════════════════════════
# API ROUTES
# ═══════════════════════════════════════════════════════════════

@app.route("/", methods=["GET"])
def index():
    """API welcome and usage info."""
    return jsonify({
        "api":     "Customer Churn Prediction API",
        "version": "2.0",
        "author":  "Built for Data Analyst Portfolio",
        "endpoints": {
            "GET  /health":         "Health check",
            "POST /predict":        "Predict churn for 1 customer",
            "POST /predict/batch":  "Predict churn for multiple customers"
        },
        "example_input": {
            "tenure": 5,
            "Contract": "Month-to-month",
            "MonthlyCharges": 85.5,
            "InternetService": "Fiber optic",
            "PaymentMethod": "Electronic check",
            "SeniorCitizen": 0
        }
    })


@app.route("/health", methods=["GET"])
def health():
    """Simple health check endpoint."""
    return jsonify({"status": "ok", "model_loaded": MODEL is not None})


@app.route("/predict", methods=["POST"])
def predict():
    """
    Predict churn probability for a single customer.

    Input  (JSON body): customer feature fields
    Output (JSON):      churn prediction + risk level + action
    """
    try:
        data = request.get_json(force=True)
        if not data:
            return jsonify({"error": "Request body is empty or not valid JSON"}), 400

        # Required fields check
        required = ["tenure", "MonthlyCharges", "Contract"]
        missing  = [f for f in required if f not in data]
        if missing:
            return jsonify({"error": f"Missing required fields: {missing}"}), 400

        # Preprocess and predict
        X    = preprocess_input(data)
        prob = float(MODEL.predict_proba(X)[0][1])
        pred = int(prob >= 0.5)
        risk = interpret_risk(prob)

        response = {
            "churn_prediction":    "Yes" if pred else "No",
            "churn_probability":   round(prob, 4),
            "churn_probability_pct": f"{prob*100:.1f}%",
            **risk,
            "input_received": {
                "tenure":          data.get("tenure"),
                "contract":        data.get("Contract"),
                "monthly_charges": data.get("MonthlyCharges"),
                "internet":        data.get("InternetService", "DSL")
            }
        }
        log.info("Prediction: %s (%.1f%%)", response["churn_prediction"], prob*100)
        return jsonify(response)

    except Exception as exc:
        log.error("Prediction error: %s", exc)
        return jsonify({"error": str(exc)}), 500


@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    """
    Predict churn for a list of customers.

    Input  (JSON): {"customers": [ {...}, {...}, ... ]}
    Output (JSON): list of predictions
    """
    try:
        body      = request.get_json(force=True)
        customers = body.get("customers", [])
        if not customers:
            return jsonify({"error": "Provide 'customers' as a list of customer objects"}), 400

        predictions = []
        for i, customer in enumerate(customers):
            try:
                X    = preprocess_input(customer)
                prob = float(MODEL.predict_proba(X)[0][1])
                pred = "Yes" if prob >= 0.5 else "No"
                risk = interpret_risk(prob)
                predictions.append({
                    "index":              i,
                    "customerID":         customer.get("customerID", f"CUSTOMER_{i+1}"),
                    "churn_prediction":   pred,
                    "churn_probability":  round(prob, 4),
                    "risk_level":         risk["risk_level"],
                    "action":             risk["action"]
                })
            except Exception as row_err:
                predictions.append({"index": i, "error": str(row_err)})

        high_risk = [p for p in predictions if "🔴" in p.get("risk_level", "")]
        return jsonify({
            "total_customers":    len(predictions),
            "high_risk_count":    len(high_risk),
            "predictions":        predictions
        })

    except Exception as exc:
        log.error("Batch prediction error: %s", exc)
        return jsonify({"error": str(exc)}), 500


# ═══════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    train_model()
    log.info("🚀 Starting Churn Prediction API on http://127.0.0.1:5000")
    log.info("   Press CTRL+C to stop.")
    app.run(host="0.0.0.0", port=5000, debug=False)
