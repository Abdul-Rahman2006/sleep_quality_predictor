from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("sleep_model.pkl")
encoders = joblib.load("encoders.pkl")
target_encoder = joblib.load("target_encoder.pkl")


def safe_encode(col, value):
    value = str(value)

    if col in encoders:
        le = encoders[col]

        if value in le.classes_:
            return le.transform([value])[0]
        else:
            return 0   # fallback for unseen values

    return value


def get_tip(prediction, stress, activity):
    tips = []

    if stress > 6:
        tips.append("Reduce stress with meditation.")

    if activity < 30:
        tips.append("Increase physical activity.")

    if prediction == "Poor":
        tips.append("Maintain consistent sleep schedule.")

    return tips


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    data = {
        "Gender": request.form["gender"],
        "Age": float(request.form["age"]),
        "Occupation": request.form["occupation"],
        "Sleep Duration": float(request.form["sleep_duration"]),
        "Physical Activity Level": float(request.form["exercise_duration"]),
        "Stress Level": int(request.form["stress_level"]),
        "BMI Category": request.form["bmi"],
        "Blood Pressure": request.form["blood_pressure"],
        "Heart Rate": float(request.form["heart_rate"]),
        "Daily Steps": float(request.form["daily_steps"])
    }

    df = pd.DataFrame([data])

    # Encode only categorical columns safely
    for col in df.columns:
        df[col] = df[col].apply(lambda x: safe_encode(col, x))

    prediction_encoded = model.predict(df)[0]
    prediction = target_encoder.inverse_transform([prediction_encoded])[0]

    tips = get_tip(
        prediction,
        data["Stress Level"],
        data["Physical Activity Level"]
    )

    return render_template("index.html", prediction=prediction, tips=tips)


if __name__ == "__main__":
    app.run(debug=True)