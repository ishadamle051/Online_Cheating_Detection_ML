from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load model artifacts once at startup.
model = joblib.load("cheating_model.pkl")
scaler = joblib.load("scaler.pkl")

# Strong defaults for your top-importance features.
DEFAULT_FEATURES = {
    "phone_distance": 520.0,
    "head_pose_forward": 1.0,
    "gaze_direction_center": 1.0,
    "head_movement": 0.05,
    "gaze_on_script": 1.0,
    "head_yaw": 0.0,
    "face_area": 22000.0,
    "head_roll": 0.0,
    "face_conf": 85.0,
    "head_pitch": 0.0,
}

TOP10_ORDER = [
    "phone_distance",
    "head_pose_forward",
    "gaze_direction_center",
    "head_movement",
    "gaze_on_script",
    "head_yaw",
    "face_area",
    "head_roll",
    "face_conf",
    "head_pitch",
]


def _to_float(value, default_value):
    """Convert any incoming value to float with fallback."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default_value)


def _resolve_feature_order():
    """
    Determine the exact feature order expected by the scaler/model.
    Priority:
    1) scaler.feature_names_in_ (best)
    2) scaler.n_features_in_ with top-10 + synthetic fallback names
    3) top-10 order
    """
    if hasattr(scaler, "feature_names_in_"):
        names = list(scaler.feature_names_in_)
        print(f"[INIT] Using scaler.feature_names_in_ ({len(names)}): {names}")
        return names

    n = int(getattr(scaler, "n_features_in_", len(TOP10_ORDER)))
    order = TOP10_ORDER[:]
    if n > len(order):
        order.extend([f"extra_feature_{i}" for i in range(1, n - len(TOP10_ORDER) + 1)])
    elif n < len(order):
        order = order[:n]

    print(f"[INIT] scaler.feature_names_in_ not found, using fallback order ({len(order)}): {order}")
    return order


FEATURE_ORDER = _resolve_feature_order()


def _build_feature_vector(payload):
    """
    Build a row vector that exactly matches expected feature count and order.
    Missing values are filled safely.
    """
    row = []
    missing = []
    for feature_name in FEATURE_ORDER:
        if feature_name in payload:
            value = _to_float(payload.get(feature_name), DEFAULT_FEATURES.get(feature_name, 0.0))
        else:
            missing.append(feature_name)
            value = float(DEFAULT_FEATURES.get(feature_name, 0.0))
        row.append(value)

    if missing:
        print(f"[ANALYZE] Missing features auto-filled with defaults: {missing}")

    return np.array([row], dtype=np.float64)


def _extract_score_from_model(transformed_features):
    """
    Return score in [0, 1]. Prefer class-1 probability if available.
    Fallback to prediction mapped to 0.0/1.0.
    """
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(transformed_features)
        score = float(probs[0][1]) if probs.shape[1] > 1 else float(probs[0][0])
    else:
        pred = model.predict(transformed_features)
        score = float(pred[0])

    # Clamp for safety.
    return max(0.0, min(1.0, score))


@app.route("/analyze", methods=["POST"])
def analyze():
    try:
        payload = request.get_json(silent=True) or {}
        if not isinstance(payload, dict):
            print(f"[ANALYZE] Invalid JSON type: {type(payload)}")
            return jsonify({"score": 0.0, "status": "Error", "error": "Invalid JSON object"}), 400

        print("\n[ANALYZE] Received payload:")
        print(payload)
        print(f"[ANALYZE] Received keys ({len(payload.keys())}): {sorted(list(payload.keys()))}")
        print(f"[ANALYZE] Expected feature count: {len(FEATURE_ORDER)}")

        raw_features = _build_feature_vector(payload)
        print(f"[ANALYZE] Feature vector shape before scaling: {raw_features.shape}")
        print(f"[ANALYZE] First row sample: {raw_features[0].tolist()}")

        scaled_features = scaler.transform(raw_features)
        print(f"[ANALYZE] Feature vector shape after scaling: {scaled_features.shape}")

        score = _extract_score_from_model(scaled_features)

        if score >= 0.75:
            status = "Cheating"
        elif score >= 0.40:
            status = "Suspicious"
        else:
            status = "Safe"

        response = {"score": round(score, 4), "status": status}
        print(f"[ANALYZE] Response: {response}")
        return jsonify(response), 200

    except Exception as exc:
        print(f"[ANALYZE] BACKEND ERROR: {type(exc).__name__}: {exc}")
        return jsonify({"score": 0.0, "status": "Error", "error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)