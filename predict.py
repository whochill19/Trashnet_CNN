import os
import json
import numpy as np
import cv2
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from src.model import IMAGE_SIZE

MODEL_PATH = "./models/best_model.h5"
TRAIN_DIR = "./data/train"  # folder preprocessing train
LABELS_PATH = "./models/labels.json"

# Load model
model = load_model(MODEL_PATH)
print("Loaded model:", MODEL_PATH)
print("Model output shape:", model.output_shape)

# Load labels
if os.path.exists(LABELS_PATH):
    with open(LABELS_PATH, "r") as f:
        class_indices = json.load(f)
    labels = {int(v): k for k, v in class_indices.items()}
    print("Loaded labels from:", LABELS_PATH)
else:
    # infer dari folder train
    classes = sorted([d for d in os.listdir(TRAIN_DIR) if os.path.isdir(os.path.join(TRAIN_DIR, d))])
    labels = {i: classes[i] for i in range(len(classes))}
    print("Inferred labels from folder:", labels)

def preprocess_image_for_model(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def predict_image(image_path, top_k=3, show_image=True):
    x = preprocess_image_for_model(image_path)

    probs = model.predict(x)[0]
    top_idx = probs.argsort()[-top_k:][::-1]
    top_results = [(labels.get(int(i), str(i)), float(probs[i])) for i in top_idx]

    if show_image:
        img_show = cv2.imread(image_path)
        img_show = cv2.cvtColor(img_show, cv2.COLOR_BGR2RGB)
        plt.imshow(img_show)
        
        title = "\n".join([f"Actual: {labels[0]}    Predict: {lab}" for lab, p in top_results])
        plt.title(title)
        plt.axis("off")
        plt.show()

    return top_results

if __name__ == "__main__":
    test_image = "./example1.jpg"  # ganti sesuai
    try:
        preds = predict_image(test_image, top_k=1)
        print("Top predictions:")
        for lab, p in preds:
            print(f"{lab}: {p*100:.2f}%")
    except FileNotFoundError as e:
        print(e)
