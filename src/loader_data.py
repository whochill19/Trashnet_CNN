import os
from kaggle.api.kaggle_api_extended import KaggleApi

def download_garbage_dataset(target_folder="dataset"):
    # Set environment variable jika belum — bisa di-comment jika kamu sudah punya ~/.kaggle/kaggle.json
    # os.environ['KAGGLE_USERNAME'] = "your_kaggle_username"
    # os.environ['KAGGLE_KEY'] = "your_kaggle_key"
    
    api = KaggleApi()
    api.authenticate()
    
    dataset_id = "asdasdasasdas/garbage-classification"  # ganti sesuai slug dataset di Kaggle
    print(f"Downloading dataset {dataset_id} ...")
    api.dataset_download_files(dataset_id, path=target_folder, unzip=True, quiet=False)
    print("Download selesai — dataset berada di folder:", target_folder)

if __name__ == "__main__":
    download_garbage_dataset()
