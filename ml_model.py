import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from sklearn.metrics import accuracy_score


df = pd.read_csv("./features/features.csv")
print(df.head())



le = LabelEncoder()
df["label"] = le.fit_transform(df["category"])

print(df.head())
print(df["label"].unique())

X = df[["colorfulness", "brightness", "saturation", "sharpness", "symmetry"]]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)



model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))


import joblib

joblib.dump(model, "aesthetic_model.pkl")
joblib.dump(le, "label_encoder.pkl")

print("Model saved successfully!")