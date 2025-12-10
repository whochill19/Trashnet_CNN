import os
import random
import matplotlib.pyplot as plt
import cv2

DATASET_PATH = "./dataset/Garbage Classification/Garbage Classification"
NUM_SAMPLES_PER_CLASS = 3     # contoh: ambil 3 gambar per kelas

classes = [d for d in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, d))]

print("Kelas yang ada:", classes)

samples = []
for cls in classes:
    cls_folder = os.path.join(DATASET_PATH, cls)
    imgs = [f for f in os.listdir(cls_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    selected = random.sample(imgs, min(len(imgs), NUM_SAMPLES_PER_CLASS))
    for img_name in selected:
        img_path = os.path.join(cls_folder, img_name)
        samples.append((cls, img_path))

# tampilkan
plt.figure(figsize=(12, 8))
for idx, (cls, img_path) in enumerate(samples):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.subplot(len(samples)//NUM_SAMPLES_PER_CLASS, NUM_SAMPLES_PER_CLASS, idx+1)
    plt.imshow(img)
    plt.title(cls)
    plt.axis('off')

plt.tight_layout()
plt.show()
