
"""
app.py — Flask web application for Phishing URL Detection
Loads all 5 trained models and serves real-time predictions.
"""

import os
import warnings
import numpy as np
import joblib

from pathlib import Path
from flask import Flask, request, jsonify, render_template
from utils import extract_features, FEATURE_NAMES

warnings.filterwarnings("ignore")

# ── Project paths ─────────────────────────────────────────────

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "saved_models"
PREPROCESS_DIR = BASE_DIR / "preprocessed_ouput"

# ── Flask app ─────────────────────────────────────────────────

app = Flask(__name__)

# ── Load scaler ───────────────────────────────────────────────

SCALER = joblib.load(PREPROCESS_DIR / "scaler.pkl")

# ── Load all five trained models ──────────────────────────────

MODELS = {
    "Logistic Regression": joblib.load(
        MODEL_DIR / "logistic_regression.pkl"
    ),
    "Random Forest": joblib.load(
        MODEL_DIR / "random_forest.pkl"
    ),
    "XGBoost": joblib.load(
        MODEL_DIR / "xgboost.pkl"
    ),
    "Voting Classifier": joblib.load(
        MODEL_DIR / "voting_classifier.pkl"
    ),
    "Stacking Classifier": joblib.load(
        MODEL_DIR / "stacking_classifier.pkl"
    ),
}

# ── Original training performance metrics ─────────────────────

MODEL_METRICS = {
    "Logistic Regression": {
        "f1": 0.9708,
        "precision": 0.9808,
        "recall": 0.9611,
        "roc_auc": 0.9932,
        "pr_auc": 0.9895,
        "accuracy": 0.9866
    },
    "Random Forest": {
        "f1": 0.9871,
        "precision": 0.9934,
        "recall": 0.9810,
        "roc_auc": 0.9981,
        "pr_auc": 0.9967,
        "accuracy": 0.9941
    },
    "XGBoost": {
        "f1": 0.9866,
        "precision": 0.9895,
        "recall": 0.9837,
        "roc_auc": 0.9980,
        "pr_auc": 0.9965,
        "accuracy": 0.9938
    },
    "Voting Classifier": {
        "f1": 0.9868,
        "precision": 0.9937,
        "recall": 0.9799,
        "roc_auc": 0.9978,
        "pr_auc": 0.9963,
        "accuracy": 0.9939
    },
    "Stacking Classifier": {
        "f1": 0.9863,
        "precision": 0.9874,
        "recall": 0.9851,
        "roc_auc": 0.9981,
        "pr_auc": 0.9967,
        "accuracy": 0.9936
    }
}


# ── Explainable URL Risk Analysis ─────────────────────────────

def build_url_risk_analysis(url, features):

    indicators = []

    def add(name, detected, detail):

        indicators.append({
            "name": name,
            "detected": bool(detected),
            "status": "Detected" if detected else "Not detected",
            "detail": detail,
            "severity": "warning" if detected else "success"
        })

    add(
        "IP address in URL",
        features[22] == 1,
        "The URL uses an IPv4 address instead of only a domain name."
    )

    add(
        "Sensitive keywords",
        features[23] == 1,
        "Words associated with account access or verification appear in the URL."
    )

    add(
        "Known URL shortener",
        features[24] == 1,
        "The hostname matches a known URL-shortening service."
    )

    add(
        "HTTPS protocol",
        features[26] == 1,
        "HTTPS is present." if features[26] == 1
        else "HTTPS is not present. This alone does not prove a URL is malicious."
    )

    add(
        "HTTPS text inside hostname",
        features[25] == 1,
        "The text 'https' appears inside the hostname, which can be misleading."
    )

    add(
        "Multiple subdomains",
        features[5] >= 3,
        f"The hostname contains {int(features[5])} subdomains."
    )

    add(
        "@ symbol",
        features[13] > 0,
        f"The URL contains {int(features[13])} '@' character(s)."
    )

    add(
        "Long URL",
        features[0] > 75,
        f"The URL contains {int(features[0])} characters."
    )

    flagged = sum(
        1 for item in indicators if item["detected"]
    )

    return {
        "indicators": indicators,
        "flagged_indicators": flagged,
        "total_indicators": len(indicators),
        "note": (
            "These URL-based indicators are clues, not proof "
            "of malicious activity. The ML model verdict is "
            "shown separately."
        )
    }


# ── Home route ────────────────────────────────────────────────

@app.route("/")
def index():

    return render_template(
        "index.html",
        metrics=MODEL_METRICS
    )


# ── URL prediction route ──────────────────────────────────────

@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json(silent=True) or {}
    url = (data.get("url") or "").strip()

    if not url:
        return jsonify({
            "error": "No URL provided."
        }), 400

    # Feature extraction
    try:

        raw_features = extract_features(url)

        if len(raw_features) != len(FEATURE_NAMES):
            raise ValueError("Unexpected number of URL features.")

        feature_array = np.array(
            raw_features,
            dtype=float
        ).reshape(1, -1)

        scaled_features = SCALER.transform(feature_array)

    except Exception as exc:

        return jsonify({
            "error": f"Feature extraction failed: {exc}"
        }), 500

    # Predictions from all five models

    results = []
    stacking_verdict = None

    for model_name, model in MODELS.items():

        try:

            prediction = int(
                model.predict(scaled_features)[0]
            )

            proba = model.predict_proba(scaled_features)[0]

            phishing_prob = float(proba[1])
            safe_prob = float(proba[0])

            result = {
                "model": model_name,
                "prediction": prediction,
                "label": (
                    "Phishing" if prediction == 1 else "Safe"
                ),
                "phishing_probability": round(
                    phishing_prob * 100, 2
                ),
                "safe_probability": round(
                    safe_prob * 100, 2
                ),
                "confidence": round(
                    max(phishing_prob, safe_prob) * 100, 2
                )
            }

            results.append(result)

            if model_name == "Stacking Classifier":
                stacking_verdict = result

        except Exception as exc:

            results.append({
                "model": model_name,
                "error": str(exc)
            })

    # Model consensus

    valid = [
        result for result in results
        if "error" not in result
    ]

    if not valid:
        return jsonify({
            "error": "All model predictions failed."
        }), 500

    phishing_votes = sum(
        1 for result in valid
        if result["prediction"] == 1
    )

    consensus = (
        "Phishing"
        if phishing_votes > len(valid) / 2
        else "Safe"
    )

    # Final response

    return jsonify({

        "url": url,

        "stacking_verdict": stacking_verdict,

        "consensus": consensus,

        "phishing_votes": phishing_votes,

        "total_models": len(valid),

        "results": results,

        "risk_analysis": build_url_risk_analysis(
            url,
            raw_features
        )

    })


# ── Run Flask application ─────────────────────────────────────

if __name__ == "__main__":

    print("\nPhishGuard AI started successfully!")
    print(f"Models loaded: {len(MODELS)}")
    print("Feature count:", len(FEATURE_NAMES))

    app.run(
        debug=True,
        host="0.0.0.0",
        port=5001
    )
