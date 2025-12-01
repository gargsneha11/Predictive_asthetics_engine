import os
import base64
from io import BytesIO
import numpy as np
import matplotlib.pyplot as plt
from django.shortcuts import render
from django.conf import settings
from .models import UploadedImage

import joblib
from PIL import Image


MODEL_PATH = os.path.join(os.path.dirname(__file__), "aesthetic_model.pkl")
ENCODER_PATH = os.path.join(os.path.dirname(__file__), "label_encoder.pkl")

model = joblib.load(MODEL_PATH)
label_encoder = joblib.load(ENCODER_PATH)


# ---------- FEATURE EXTRACTION ----------
def extract_features(image_path):
    try:
        image = Image.open(image_path).convert("RGB")
        img_np = np.array(image)

        colorfulness = img_np.std()
        brightness = img_np.mean()
        saturation = img_np.var()

        sharpness = 0.5
        symmetry = 0.5

        return [colorfulness, brightness, saturation, sharpness, symmetry]

    except Exception as e:
        print("Error extracting:", e)
        return None


# ---------- GENERATE MATPLOTLIB GRAPH AS BASE64 ----------
def generate_feature_graph(features):
    labels = ["Colorfulness", "Brightness", "Saturation", "Sharpness", "Symmetry"]

    plt.figure(figsize=(6, 4))
    plt.bar(labels, features)
    plt.xticks(rotation=30)
    plt.title("Image Aesthetic Feature Scores")
    plt.tight_layout()

    # Convert to Base64
    buffer = BytesIO()
    plt.savefig(buffer, format="png")
    buffer.seek(0)
    img_base64 = base64.b64encode(buffer.getvalue()).decode()
    plt.close()

    return img_base64


# ---------- DJANGO VIEW ----------
def upload_image(request):
    prediction = None
    image_url = None
    graph_image = None

    if request.method == "POST":
        img_file = request.FILES["image"]

        saved_img = UploadedImage.objects.create(image=img_file)
        image_path = os.path.join(settings.MEDIA_ROOT, saved_img.image.name)
        image_url = saved_img.image.url

        features = extract_features(image_path)

        if features:
            features_arr = np.array(features).reshape(1, -1)

            pred_label = model.predict(features_arr)
            prediction = label_encoder.inverse_transform(pred_label)[0]

            # Generate graph
            graph_image = generate_feature_graph(features)

    return render(request, "predictor/upload.html", {
        "prediction": prediction,
        "image_url": image_url,
        "graph_image": graph_image,
    })
