import os
import shutil

DATASET_PATH = "dataset/Garbage Classification/Garbage Classification"
OUTPUT_PATH = "data"

# txt files
TRAIN_LIST = os.path.join("dataset", "one-indexed-files-notrash_train.txt")
VAL_LIST = os.path.join("dataset", "one-indexed-files-notrash_val.txt")
TEST_LIST = os.path.join("dataset", "one-indexed-files-notrash_test.txt")

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def find_file(filename):
    """Cari file di semua subfolder kelas"""
    for root, dirs, files in os.walk(DATASET_PATH):
        if filename in files:
            return os.path.join(root, filename)
    return None

def process_split(txt_file, split_name):
    with open(txt_file, "r") as f:
        lines = f.read().splitlines()

    count = 0
    for line in lines:
        line = line.strip()
        if not line:
            continue

        parts = line.split()
        if len(parts) < 1:
            print(f"Skipping invalid line: {line}")
            continue

        filename = parts[0]

        src = find_file(filename)
        if not src:
            print(f"File missing: {filename}")
            continue

        # ambil nama kelas dari folder parent
        class_name = os.path.basename(os.path.dirname(src))

        dst_dir = os.path.join(OUTPUT_PATH, split_name, class_name)
        ensure_dir(dst_dir)
        dst = os.path.join(dst_dir, filename)

        shutil.copy(src, dst)
        count += 1

    print(f"{split_name} done. Total copied: {count} images")

if __name__ == "__main__":
    ensure_dir(OUTPUT_PATH)

    process_split(TRAIN_LIST, "train")
    process_split(VAL_LIST, "val")
    process_split(TEST_LIST, "test")

    print("Dataset preprocessing completed successfully!")
