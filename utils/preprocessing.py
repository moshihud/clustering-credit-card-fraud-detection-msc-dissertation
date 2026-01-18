"""
Data preprocessing utilities
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import warnings

warnings.filterwarnings("ignore")


def standardize_features(X):
    """
    Standardize Amount and Time features
    """

    print("[Preprocessing] Standardizing features (Amount, Time)...")

    scaler = StandardScaler()
    X_scaled = X.copy()

    if "Amount" in X_scaled.columns:
        X_scaled["Amount"] = scaler.fit_transform(X[["Amount"]])

    if "Time" in X_scaled.columns:
        X_scaled["Time"] = scaler.fit_transform(X[["Time"]])

    print("[Preprocessing] Standardization complete!")

    return X_scaled


def apply_smote(X, y, sampling_strategy=0.5, random_state=42):
    """
    Apply SMOTE for balanced training data
    """
    print(f"[Preprocessing] Applying SMOTE (sampling_strategy={sampling_strategy})...")
    print(f"[Preprocessing] Before SMOTE: {len(y):,} samples")

    smote = SMOTE(sampling_strategy=sampling_strategy, random_state=random_state)
    X_resampled, y_resampled = smote.fit_resample(X, y)

    print(f"[Preprocessing] After SMOTE: {len(y_resampled):,} samples")
    print(f"[Preprocessing] Class distribution:")
    print(
        f"[Preprocessing]   - Normal (0): {(y_resampled==0).sum():,} ({np.mean(y_resampled==0)*100:.2f}%)"
    )
    print(
        f"[Preprocessing]   - Fraud (1): {(y_resampled==1).sum():,} ({np.mean(y_resampled==1)*100:.2f}%)"
    )

    return X_resampled, y_resampled
