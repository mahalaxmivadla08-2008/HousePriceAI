from sklearn.datasets import fetch_openml
import pandas as pd
from pathlib import Path

# Download the Ames Housing dataset
print("Downloading Ames Housing dataset...")

data = fetch_openml(
    name="house_prices",
    version=1,
    as_frame=True
)

df = data.frame

# Create the raw data folder if needed
Path("data/raw").mkdir(parents=True, exist_ok=True)

# Save the dataset
df.to_csv("data/raw/ames_housing.csv", index=False)

print("\nDataset downloaded successfully!")
print("Dataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

print("\nSaved to: data/raw/ames_housing.csv")