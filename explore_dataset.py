import io
import os
import pandas as pd
from PIL import Image

train = pd.read_parquet("train-00000-of-00001.parquet")

os.makedirs("sample_images", exist_ok=True)

for i in range(10):
    row = train.iloc[i]

    image_bytes = row["image"]["bytes"]
    image = Image.open(io.BytesIO(image_bytes))

    label = row["label"]

    image.save(f"sample_images/label_{label}_image_{i}.png")

    print(f"Saved label_{label}_image_{i}.png")

print("Done!")