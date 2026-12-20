from pathlib import Path
from flask import Flask, jsonify, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
model = joblib.load(BASE_DIR / "sleep_model.pkl")
encoders = joblib.load(BASE_DIR / "encoders.pkl")
target_encoder = joblib.load(BASE_DIR / "target_encoder.pkl")

feature_path = BASE_DIR / "feature_columns.pkl"
feature_columns = (
    joblib.load(feature_path)
    if feature_path.exists()
    else list(model.feature_names_in_)
)


def safe_encode(col, value):
    if col in encoders:
        cleaned = str(value).strip()
        le = encoders[col]
        if cleaned in le.classes_:
            return le.transform([cleaned])[0]
        return 0
    return float(value)


def get_tip(prediction, stress, activity, screen_time, caffeine):
    tips = []
    if stress > 6:
        tips.append("Reduce stress with meditation or deep breathing.")
    if activity < 30:
        tips.append("Increase daily physical activity.")
    if screen_time > 4:
        tips.append("Cut back on screen time, especially 1 hour before bed.")
    if caffeine > 200:
        tips.append("Lower caffeine intake and avoid coffee/tea after afternoon.")
    if prediction == "POOR":
        tips.append("Maintain a consistent sleep schedule.")
    return tips


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or request.form

    data = {
        "Gender": payload["gender"],
        "Age": float(payload["age"]),
        "Occupation": payload["occupation"],
        "Sleep Duration": float(payload["sleep_duration"]),
        "Physical Activity Level": float(payload["exercise_duration"]),
        "Stress Level": int(payload["stress_level"]),
        "BMI Category": payload["bmi"],
        "Blood Pressure": payload["blood_pressure"],
        "Heart Rate": float(payload["heart_rate"]),
        "Daily Steps": float(payload["daily_steps"]),
        "Screen Time": float(payload["screen_time"]),
        "Caffeine Intake": float(payload["caffeine_intake"]),
    }

    df = pd.DataFrame([data])
    for col in df.columns:
        df[col] = df[col].apply(lambda x: safe_encode(col, x))

    df = df.reindex(columns=feature_columns, fill_value=0).astype(float)

    prediction_encoded = model.predict(df)[0]
    prediction = str(target_encoder.inverse_transform([prediction_encoded])[0])

    tips = get_tip(
        prediction,
        data["Stress Level"],
        data["Physical Activity Level"],
        data["Screen Time"],
        data["Caffeine Intake"],
    )

    return jsonify({"prediction": prediction, "tips": tips})


if __name__ == "__main__":
    app.run(debug=True)