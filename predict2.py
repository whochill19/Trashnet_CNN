import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from src.model import IMAGE_SIZE

train_dir = "./data/train"
model = load_model("./models/best_model.h5")

# Labels dari folder train
classes = sorted([d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))])
labels = {i: classes[i] for i in range(len(classes))}

def preprocess_image(img_path):
    img = image.load_img(img_path, target_size=(IMAGE_SIZE, IMAGE_SIZE))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = x / 255.0
    return x, img

def interactive_predict():
    print("Available categories:")
    for idx, cls in labels.items():
        print(f"{idx}: {cls}")

    try:
        cat = int(input('Enter any category by index (Actual): '))
        ind = int(input('Enter any index to test: '))
        
        directory = os.path.join(train_dir, labels[cat])
        img_files = sorted(os.listdir(directory))
        img_path = os.path.join(directory, img_files[ind])
        
        x, img_show = preprocess_image(img_path)
        probs = model.predict(x)[0]
        
        # Top-3 prediksi
        top_idx = probs.argsort()[-3:][::-1]
        top_results = [(labels[i], probs[i]*100) for i in top_idx]
        
        # Prediksi top-1
        predicted_cat = top_results[0][0]
        
        # Tampilkan gambar dengan title
        plt.figure(figsize=(6,6))
        plt.imshow(img_show)
        plt.xticks([])
        plt.yticks([])
        
        title_text = f"Actual: {labels[cat]}    Predict: {predicted_cat}"
        plt.title(title_text, fontsize=12)
        plt.show()
        
        # Cetak top-3 prediksi di console
        print("Top-3 predictions:")
        for lab, p in top_results:
            print(f"{lab}: {p:.2f}%")
            
    except Exception as e:
        print("Invalid value or error:", e)

if __name__ == "__main__":
    interactive_predict()
