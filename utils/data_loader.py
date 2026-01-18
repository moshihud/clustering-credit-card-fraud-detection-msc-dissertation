"""
Data loading utilities
"""

import pandas as pd
import os


def load_creditcard_data(data_path="data/creditcard.csv"):
    """
    Load Credit Card Fraud Detection dataset
    """
    print(f"[Data Loader] Loading data from: {data_path}")

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    df = pd.read_csv(data_path)
    print(f"[Data Loader] Dataset loaded successfully!")
    print(f"[Data Loader] Total samples: {len(df):,}")
    print(f"[Data Loader] Features: {len(df.columns) - 1}")

    X = df.drop("Class", axis=1)
    y = df["Class"]

    print(f"[Data Loader] Class distribution:")
    print(f"[Data Loader]   - Normal (0): {(y==0).sum():,} ({(y==0).mean()*100:.2f}%)")
    print(f"[Data Loader]   - Fraud (1): {(y==1).sum():,} ({(y==1).mean()*100:.2f}%)")

    return X, y
