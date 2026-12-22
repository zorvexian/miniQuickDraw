import os
import urllib.request

CLASSES = [
    "apple",
    "banana",
    "car",
    "cat",
    "dog",
    "house",
    "tree",
    "fish",
    "star",
    "circle",
    "clock",
    "bicycle",
    "flower",
    "sun",
    "airplane"
]

BASE_URL = (
    "https://storage.googleapis.com/"
    "quickdraw_dataset/full/numpy_bitmap/"
)

OUTPUT_DIR = "dataset/raw"

os.makedirs(OUTPUT_DIR, exist_ok=True)

for class_name in CLASSES:

    url = BASE_URL + class_name + ".npy"

    output_path = os.path.join(
        OUTPUT_DIR,
        class_name + ".npy"
    )

    print(f"Downloading {class_name}...")

    try:
        urllib.request.urlretrieve(
            url,
            output_path
        )

        print(f"Downloaded: {class_name}")

    except Exception as e:
        print(f"Error downloading {class_name}: {e}")

print("Dataset download completed!")
