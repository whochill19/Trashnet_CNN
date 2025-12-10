import os
import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
from src.model import IMAGE_SIZE

VAL_DIR = "./data/val"
MODEL_PATH = "./models/best_model.h5"
BATCH_SIZE = 32

# Load Model
model = load_model(MODEL_PATH)
print("Model loaded:", MODEL_PATH)

# Data loader untuk evaluasi
eval_datagen = ImageDataGenerator(rescale=1./255)
val_gen = eval_datagen.flow_from_directory(
    VAL_DIR,
    target_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

labels = list(val_gen.class_indices.keys())

# Prediksi seluruh data validasi
y_pred_prob = model.predict(val_gen)
y_pred = np.argmax(y_pred_prob, axis=1)
y_true = val_gen.classes

# Evaluasi metrik akurasi & loss
loss, acc = model.evaluate(val_gen)
print(f"\nValidation Loss: {loss:.4f}")
print(f"Validation Accuracy: {acc:.4f}")

# Classification Report
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=labels))

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels, yticklabels=labels)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
