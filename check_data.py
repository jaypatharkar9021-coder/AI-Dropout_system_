import pandas as pd

# Load dataset
df = pd.read_csv("data/dropout_data.csv", sep=";")

# Basic information
print("Dataset shape:", df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())

print("\nTarget distribution:")
print(df["Target"].value_counts())