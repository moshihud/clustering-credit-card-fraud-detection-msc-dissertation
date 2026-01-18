"""
Standard K-Means Clustering Algorithm
"""

import numpy as np


def kmeans(data, k, max_iterations=100):
    """Standard K-Means implementation"""
    if not isinstance(data, np.ndarray):
        data = data if isinstance(data, np.ndarray) else np.array(data)

    print(f"    [Standard K-Means] Initializing with k={k}")

    # Initialize centroids
    idx = np.random.choice(data.shape[0], k, replace=False)
    centroids = data[idx]

    iteration = 0
    converged = False

    while iteration < max_iterations and not converged:
        # Calculate distances
        distances = np.sum(
            (data[:, np.newaxis, :] - centroids[np.newaxis, :, :]) ** 2, axis=2
        )

        # Assign labels
        labels = np.argmin(distances, axis=1)

        # Update centroids
        new_centroids = []
        for i in range(k):
            cluster_points = data[labels == i]
            if len(cluster_points) > 0:
                new_centroids.append(cluster_points.mean(axis=0))
            else:
                new_centroids.append(centroids[i])
        new_centroids = np.array(new_centroids)

        if np.allclose(centroids, new_centroids):
            converged = True

        centroids = new_centroids
        iteration += 1

        if iteration % 20 == 0:
            print(f"    [Standard K-Means] Iteration {iteration}/{max_iterations}")

    print(f"    [Standard K-Means] Converged in {iteration} iterations")
    return labels


def standard_kmeans(X, y, k, random_state=42):
    """
    Run Standard K-Means clustering
    """
    print(f"  [Standard K-Means] Starting clustering with k={k}")
    np.random.seed(random_state)

    X_array = X.values if hasattr(X, "values") else np.array(X)

    labels = kmeans(X_array, k=k, max_iterations=100)

    print(
        f"  [Standard K-Means] Clustering complete. Generated {len(np.unique(labels))} clusters"
    )

    return labels
