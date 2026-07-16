import pandas as pd

train = pd.read_parquet("train-00000-of-00001.parquet")

print("Unique Labels:")
print(sorted(train["label"].unique()))

print("\nLabel Counts:")
print(train["label"].value_counts())