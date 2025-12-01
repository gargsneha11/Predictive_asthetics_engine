import cv2
import numpy as np
import os
from colorthief import ColorThief
from PIL import Image
import pandas as pd

# Function: Colorfulness
def colorfulness(image):
    (B, G, R) = cv2.split(image.astype("float"))
    rg = np.absolute(R - G)
    yb = np.absolute(0.5 * (R + G) - B)
    rbMean, rbStd = (np.mean(rg), np.std(rg))
    ybMean, ybStd = (np.mean(yb), np.std(yb))
    stdRoot = np.sqrt((rbStd ** 2) + (ybStd ** 2))
    meanRoot = np.sqrt((rbMean ** 2) + (ybMean ** 2))
    return stdRoot + (0.3 * meanRoot)

# Function: Brightness
def brightness(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return np.mean(hsv[:, :, 2])

# Function: Saturation
def saturation(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return np.mean(hsv[:, :, 1])

# Function: Sharpness
def sharpness(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

# Function: Symmetry Score
def symmetry(image):
    h, w, _ = image.shape
    left = image[:, :w//2]
    right = image[:, w//2:]
    right_flipped = cv2.flip(right, 1)
    return np.mean(cv2.absdiff(left, right_flipped))

# Function: Process image & extract features
def extract_features(image_path):
    try:
        image = cv2.imread(image_path)
        image = cv2.resize(image, (300, 300))
    except:
        return None
    
    features = {
        "colorfulness": colorfulness(image),
        "brightness": brightness(image),
        "saturation": saturation(image),
        "sharpness": sharpness(image),
        "symmetry": symmetry(image)
    }
    return features

# Main
dataset_path = "../dataset"
output = []

for folder in os.listdir(dataset_path):
    folder_path = os.path.join(dataset_path, folder)

    if not os.path.isdir(folder_path):
        continue

    for img in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img)
        feats = extract_features(img_path)

        if feats:
            feats["image"] = img
            feats["category"] = folder
            output.append(feats)

df = pd.DataFrame(output)
df.to_csv("../features/features.csv", index=False)

print("Feature extraction complete! Saved to features.csv")
