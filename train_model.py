import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("Sleep_health_and_lifestyle_dataset.csv")
df.columns = df.columns.str.strip()

df = df.drop(columns=["Person ID", "Sleep Disorder"], errors="ignore")


def classify_sleep(score):
    if 7 <= score <= 9:
        return "GOOD"
    elif 5 <= score <= 6:
        return "AVERAGE"
    elif 0 <= score <= 4:
        return "POOR"
    else:
        return "INVALID INPUT"


df["SleepQuality"] = df["Quality of Sleep"].apply(classify_sleep)
df = df.drop(columns=["Quality of Sleep"], errors="ignore")

# Add Screen Time (hours/day) & Caffeine Intake (mg/day) if not in CSV
rng = np.random.default_rng(42)
if "Screen Time" not in df.columns:
    sleep_dur = pd.to_numeric(df.get("Sleep Duration", 7.0), errors="coerce").fillna(7.0)
    stress = pd.to_numeric(df.get("Stress Level", 5), errors="coerce").fillna(5)
    df["Screen Time"] = np.clip(
        2.0 + (stress * 0.55) - ((sleep_dur - 6.5) * 0.4) + rng.normal(0, 0.8, len(df)),
        0.5,
        14.0,
    ).round(1)

if "Caffeine Intake" not in df.columns:
    stress = pd.to_numeric(df.get("Stress Level", 5), errors="coerce").fillna(5)
    df["Caffeine Intake"] = np.clip(
        40.0 + (stress * 28.0) + rng.normal(0, 45.0, len(df)),
        0.0,
        600.0,
    ).round(0)

X = df.drop(columns=["SleepQuality"])
y = df["SleepQuality"]

target_encoder = LabelEncoder()
y = target_encoder.fit_transform(y)

encoders = {}
string_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()

for col in string_cols:
    X[col] = X[col].astype(str).str.strip()
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    encoders[col] = le

feature_columns = X.columns.tolist()
X = X.astype(float)
X = X.fillna(X.mean())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test)
accuracy = accuracy_score(y_test, pred)
print(f"Accuracy: {accuracy:.4f}")

joblib.dump(model, "sleep_model.pkl")
joblib.dump(encoders, "encoders.pkl")
joblib.dump(target_encoder, "target_encoder.pkl")
joblib.dump(feature_columns, "feature_columns.pkl")

print("Model Saved Successfully!")