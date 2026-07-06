import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
 
df = pd.read_csv("Sleep_health_and_lifestyle_dataset.csv")
 
df.columns = df.columns.str.strip()
 
df.drop(columns=["Person ID", "Sleep Disorder"], inplace=True, errors="ignore")
 
def classify_sleep(score):
  if 7 <= score <=9:
     return "GOOD"
  elif 5 <= score <=6:
     return "AVERAGE"
  elif 0 <= score <=4:
     return "POOR"
  else:
     return "INVALID INPUT"
     
df["SleepQuality"] = df["Quality of Sleep"].apply(classify_sleep)
df.drop("Quality of Sleep", axis=1, inplace=True)
 
X = df.drop("SleepQuality", axis=1)
y = df["SleepQuality"]
 
target_encoder = LabelEncoder()
y = target_encoder.fit_transform(y)
 
encoders = {}
 
string_cols = X.select_dtypes(include=['object', 'string']).columns.tolist()
 
for col in string_cols:
    X[col] = X[col].astype(str).str.strip()
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    encoders[col] = le
 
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
 
print("Model Saved Successfully!")
 