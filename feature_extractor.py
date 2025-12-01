import cv2
import numpy as np

def colorfulness(image):
    (B, G, R) = cv2.split(image.astype("float"))
    rg = np.absolute(R - G)
    yb = np.absolute(0.5 * (R + G) - B)
    rbMean, rbStd = (np.mean(rg), np.std(rg))
    ybMean, ybStd = (np.mean(yb), np.std(yb))
    stdRoot = np.sqrt((rbStd ** 2) + (ybStd ** 2))
    meanRoot = np.sqrt((rbMean ** 2) + (ybMean ** 2))
    return stdRoot + (0.3 * meanRoot)

def brightness(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return np.mean(hsv[:, :, 2])

def saturation(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return np.mean(hsv[:, :, 1])

def sharpness(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def symmetry(image):
    h, w, _ = image.shape
    left = image[:, :w//2]
    right = image[:, w//2:]
    right_flipped = cv2.flip(right, 1)
    return np.mean(cv2.absdiff(left, right_flipped))

def extract_features(image_path):
    try:
        image = cv2.imread(image_path)
        image = cv2.resize(image, (300, 300))
    except:
        return None

    return {
        "colorfulness": colorfulness(image),
        "brightness": brightness(image),
        "saturation": saturation(image),
        "sharpness": sharpness(image),
        "symmetry": symmetry(image)
    }
