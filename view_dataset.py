import io
import os

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

train = pd.read_parquet("train-00000-of-00001.parquet")

print("Dataset shape:", train.shape)
print("\nFirst 5 rows:")
print(train.head())

print("\nShowing all images...")
output_folder = "all_images"
os.makedirs(output_folder, exist_ok=True)

for index, row in train.iterrows():
    image_info = row["image"]
    image_bytes = image_info["bytes"]
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    output_path = os.path.join(output_folder, f"image_{index}.png")
    image.save(output_path)

    print(f"[{index}] label={row['label']} saved to {output_path}")

print("\nAll images were saved to the folder:", output_folder)
print("You can open them from File Explorer.")

print("\nAll labels:")
print(train["label"].unique())

print("\nLabel distribution:")
print(train["label"].value_counts())