
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "raw" / "commits.parquet"

df = pd.read_parquet(DATA_PATH)

print("\nDATASET SHAPE:")
print(df.shape)

print("\nFIRST FIVE ROWS:")
print(df.head())

print("\nCOLUMN NAMES:")
print(df.columns.tolist())

print("\nDATA TYPES:")
print(df.dtypes)

print("\nTARGET DISTRIBUTION:")
print(df["y"].value_counts())

print("\nMISSING VALUES:")
print(df.isnull().sum())