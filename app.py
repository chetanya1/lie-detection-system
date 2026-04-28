from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import numpy as np
import joblib
from tensorflow.keras.models import load_model

app = Flask(__name__)
CORS(app)

# -----------------------------
# Load trained CNN model
# -----------------------------
model = load_model("models/ecg_cnn_model.h5")

# Load scaler used during training
scaler = joblib.load("models/scaler.pkl")

# -----------------------------
# Global variables
# -----------------------------
WINDOW_SIZE = 1400
latest_ecg = 0
ecg_buffer = []

class_labels = ["Baseline", "Stress", "Amusement", "Meditation"]

# -----------------------------
# Routes
# -----------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/data", methods=["POST"])
def receive_data():
    global latest_ecg, ecg_buffer

    data = request.json

    if "ecg" not in data:
        return jsonify({"error": "No ECG data received"}), 400

    latest_ecg = data["ecg"]
    ecg_buffer.append(latest_ecg)

    # Keep only last 1400 samples
    if len(ecg_buffer) > WINDOW_SIZE:
        ecg_buffer.pop(0)

    return jsonify({"status": "ok"})


@app.route("/live")
def live():
    prediction = "Waiting for enough data"

    if len(ecg_buffer) >= WINDOW_SIZE:

        # Take last 1400 samples
        window = np.array(ecg_buffer[-WINDOW_SIZE:])

        # Reshape for scaler
        window_scaled = scaler.transform(window.reshape(1, -1))

        # Reshape for CNN (batch, time, channel)
        window_scaled = window_scaled.reshape(1, WINDOW_SIZE, 1)

        # Predict
        pred = model.predict(window_scaled, verbose=0)
        predicted_class = np.argmax(pred)

        prediction = class_labels[predicted_class]

    return jsonify({
        "ecg": latest_ecg,
        "prediction": prediction
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)