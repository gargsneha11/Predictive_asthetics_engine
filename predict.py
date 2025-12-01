import joblib
from feature_extractor import extract_features
import pandas as pd

# Load saved model and label encoder
model = joblib.load("aesthetic_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")

def predict_image(image_path):
    # extract features from the new image
    features = extract_features(image_path)

    if features is None:
        print("Error: Cannot read image.")
        return

    # convert features into dataframe for prediction
    df = pd.DataFrame([features])

    # predict label
    prediction = model.predict(df)[0]

    # convert numeric label to category name
    category_name = label_encoder.inverse_transform([prediction])[0]

    print("\n🔮 Prediction Results")
    print("----------------------")
    print(f"Image: {image_path}")
    print(f"Predicted Category: {category_name}")
    print(f"Aesthetic Score (0–1): {model.predict_proba(df).max():.2f}")

# Run
image_path = input("Enter image path: ")
predict_image(image_path)
