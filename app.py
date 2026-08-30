"""
app.py
------
Flask REST API for Kharcho's trip cost prediction model.

Endpoints:
    GET  /health   -> liveness check
    POST /predict  -> predict total + category-wise trip costs

Run locally:
    python app.py
    (serves on http://0.0.0.0:5000)
"""

import json
import logging
import os

import joblib
import numpy as np
from flask import Flask, jsonify, request
from flask_cors import CORS

# noqa: F401 - required so joblib can unpickle the saved TargetEncoder,
# which was pickled with module path "preprocessing.TargetEncoder"
from preprocessing import TargetEncoder

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("kharcho-api")

MODELS_DIR = os.environ.get("MODELS_DIR", "models")

app = Flask(__name__)
CORS(app)  # allow the Android app / any origin to call this API

# ---------------------------------------------------------------------
# Load models + preprocessing objects ONCE at startup
# ---------------------------------------------------------------------
_total_model = None
_category_model = None
_target_encoder = None
_onehot_encoder = None
_metadata = None


def load_artifacts():
    global _total_model, _category_model, _target_encoder, _onehot_encoder, _metadata

    logger.info(f"Loading model artifacts from '{MODELS_DIR}/' ...")
    _total_model = joblib.load(os.path.join(MODELS_DIR, "total_cost_model.joblib"))
    _category_model = joblib.load(os.path.join(MODELS_DIR, "category_cost_model.joblib"))
    _target_encoder = joblib.load(os.path.join(MODELS_DIR, "target_encoder.joblib"))
    _onehot_encoder = joblib.load(os.path.join(MODELS_DIR, "onehot_encoder.joblib"))

    with open(os.path.join(MODELS_DIR, "metadata.json")) as f:
        _metadata = json.load(f)

    logger.info(
        f"Loaded models. best_total_model={_metadata['best_total_model']}, "
        f"best_category_model={_metadata['best_category_model']}"
    )


VALID_TRANSPORT_MODES = ["Flight", "Train", "Bus", "Car", "Bike"]
VALID_ACCOMMODATION_TYPES = ["Budget Hostel", "3 Star Hotel", "4 Star Hotel", "Resort", "Homestay"]
VALID_SEASONS = ["Summer", "Winter", "Monsoon"]

REQUIRED_FIELDS = [
    "destination",
    "duration_days",
    "group_size",
    "transport_mode",
    "accommodation_type",
    "season",
]


class ValidationError(Exception):
    pass


def validate_and_clean_input(payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise ValidationError("Request body must be a JSON object.")

    missing = [f for f in REQUIRED_FIELDS if f not in payload]
    if missing:
        raise ValidationError(f"Missing required field(s): {', '.join(missing)}")

    destination = payload["destination"]
    if not isinstance(destination, str) or not destination.strip():
        raise ValidationError("'destination' must be a non-empty string.")
    destination = destination.strip()

    try:
        duration_days = int(payload["duration_days"])
    except (TypeError, ValueError):
        raise ValidationError("'duration_days' must be an integer.")
    if not (1 <= duration_days <= 60):
        raise ValidationError("'duration_days' must be between 1 and 60.")

    try:
        group_size = int(payload["group_size"])
    except (TypeError, ValueError):
        raise ValidationError("'group_size' must be an integer.")
    if not (1 <= group_size <= 50):
        raise ValidationError("'group_size' must be between 1 and 50.")

    transport_mode = payload["transport_mode"]
    if transport_mode not in VALID_TRANSPORT_MODES:
        raise ValidationError(
            f"'transport_mode' must be one of {VALID_TRANSPORT_MODES}, got '{transport_mode}'."
        )

    accommodation_type = payload["accommodation_type"]
    if accommodation_type not in VALID_ACCOMMODATION_TYPES:
        raise ValidationError(
            f"'accommodation_type' must be one of {VALID_ACCOMMODATION_TYPES}, got '{accommodation_type}'."
        )

    season = payload["season"]
    if season not in VALID_SEASONS:
        raise ValidationError(f"'season' must be one of {VALID_SEASONS}, got '{season}'.")

    return {
        "destination": destination,
        "duration_days": duration_days,
        "group_size": group_size,
        "transport_mode": transport_mode,
        "accommodation_type": accommodation_type,
        "season": season,
    }


def build_feature_vector(clean: dict) -> np.ndarray:
    """Mirrors the exact preprocessing done in train.py's build_feature_matrix,
    for a single input row."""
    import pandas as pd

    numeric = np.array([[clean["duration_days"], clean["group_size"]]], dtype=float)

    dest_series = pd.Series([clean["destination"]])
    dest_encoded = _target_encoder.transform(dest_series)

    onehot_df = pd.DataFrame(
        [[clean["transport_mode"], clean["accommodation_type"], clean["season"]]],
        columns=["transport_mode", "accommodation_type", "season"],
    )
    onehot_encoded = _onehot_encoder.transform(onehot_df)

    X = np.hstack([numeric, dest_encoded, onehot_encoded])
    return X


@app.route("/health", methods=["GET"])
def health():
    ready = all(x is not None for x in [_total_model, _category_model, _target_encoder, _onehot_encoder])
    return jsonify({"status": "ok" if ready else "loading", "models_loaded": ready}), (200 if ready else 503)


@app.route("/predict", methods=["POST"])
def predict():
    # --- input validation (400s) ---
    if not request.is_json:
        return jsonify({"error": "Request must have Content-Type: application/json"}), 400

    try:
        payload = request.get_json(silent=False)
    except Exception:
        return jsonify({"error": "Malformed JSON body."}), 400

    try:
        clean = validate_and_clean_input(payload)
    except ValidationError as e:
        return jsonify({"error": str(e)}), 400

    # --- inference (500s on unexpected model failure) ---
    try:
        X = build_feature_vector(clean)

        total_cost = float(_total_model.predict(X)[0])
        cat_pred = _category_model.predict(X)[0]
        transport_cost, accommodation_cost, food_cost, activities_cost = [float(v) for v in cat_pred]

        # Category predictions come from a separate model than total_cost,
        # so they won't sum exactly to total_cost. Rescale categories
        # proportionally so the breakdown is internally consistent with
        # the headline total_cost figure shown to the user.
        cat_sum = transport_cost + accommodation_cost + food_cost + activities_cost
        if cat_sum > 0:
            scale = total_cost / cat_sum
            transport_cost *= scale
            accommodation_cost *= scale
            food_cost *= scale
            activities_cost *= scale

        transport_cost = max(0.0, round(transport_cost, 2))
        accommodation_cost = max(0.0, round(accommodation_cost, 2))
        food_cost = max(0.0, round(food_cost, 2))
        activities_cost = max(0.0, round(activities_cost, 2))
        total_cost = round(total_cost, 2)
        per_person_cost = round(total_cost / clean["group_size"], 2)

        response = {
            "total_cost": total_cost,
            "transport_cost": transport_cost,
            "accommodation_cost": accommodation_cost,
            "food_cost": food_cost,
            "activities_cost": activities_cost,
            "per_person_cost": per_person_cost,
        }
        return jsonify(response), 200

    except Exception:
        logger.exception("Model inference failed")
        return jsonify({"error": "Internal model error while generating prediction."}), 500


@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Not found. Available endpoints: GET /health, POST /predict"}), 404


load_artifacts()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
