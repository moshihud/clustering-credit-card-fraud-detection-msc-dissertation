"""
Evaluation utilities
"""

from sklearn.metrics import adjusted_rand_score


def calculate_ari(y_true, y_pred):
    """
    Calculate Adjusted Rand Index (ARI)
    """
    ari = adjusted_rand_score(y_true, y_pred)
    return ari
