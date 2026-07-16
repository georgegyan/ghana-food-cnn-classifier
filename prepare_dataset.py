import io
import os
import pandas as pd
from PIL import Image

# Create folders
os.makedirs("food_dataset/train", exist_ok=True)
os.makedirs("food_dataset/validation", exist_ok=True)

# Load parquet files
train_df = pd.read_parquet("train-00000-of-00001.parquet")
val_df = pd.read_parquet("validation-00000-of-00001.parquet")

def save_images(df, split):
    for idx, row in df.iterrows():

        label = str(row["label"])

        folder = os.path.join(
            "food_dataset",
            split,
            label
        )

        os.makedirs(folder, exist_ok=True)

        image_bytes = row["image"]["bytes"]

        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        image.save(
            os.path.join(
                folder,
                f"{idx}.jpg"
            )
        )

save_images(train_df, "train")
save_images(val_df, "validation")

print("Dataset prepared successfully!")