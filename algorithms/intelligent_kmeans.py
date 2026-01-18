"""
Intelligent K-Means (iK-Means) Algorithm
Uses anomaly detection to determine clusters
"""

import numpy as np
from sklearn.neighbors import NearestNeighbors


def kmeans_simple(data, k=None, centroids=None, max_iterations=100):
    """Simple K-Means for final clustering"""
    if centroids is None:
        idx = np.random.choice(data.shape[0], k, replace=False)
        centroids = data[idx]
    else:
        centroids = np.asarray(centroids)
        k = centroids.shape[0]

    for iteration in range(max_iterations):
        distances = np.sum(
            (data[:, np.newaxis, :] - centroids[np.newaxis, :, :]) ** 2, axis=2
        )
        labels = np.argmin(distances, axis=1)

        new_centroids = []
        for i in range(k):
            cluster_points = data[labels == i]
            if len(cluster_points) > 0:
                new_centroids.append(cluster_points.mean(axis=0))
            else:
                new_centroids.append(centroids[i])
        new_centroids = np.array(new_centroids)

        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids

    return labels, centroids


def anomalous_pattern_sampling(data, threshold_percentile=90, n_neighbors=100):
    """Detect anomalous patterns using k-NN"""
    n_samples = data.shape[0]

    nbrs = NearestNeighbors(
        n_neighbors=min(n_neighbors, n_samples - 1), algorithm="auto", n_jobs=-1
    )
    nbrs.fit(data)

    distances, _ = nbrs.kneighbors(data)
    avg_distances = distances.mean(axis=1)

    threshold = np.percentile(avg_distances, threshold_percentile)
    anomalous_mask = avg_distances > threshold

    S_t = data[anomalous_mask]
    normal_points = data[~anomalous_mask]

    if len(normal_points) > 0:
        c_t = normal_points.mean(axis=0)
    else:
        c_t = data.mean(axis=0)

    return S_t, c_t, ~anomalous_mask


def intelligent_kmeans(
    X,
    y,
    k,
    max_clusters=None,
    contribution_threshold=0.5,
    n_neighbors=100,
    random_state=42,
):
    """
    Run Intelligent K-Means clustering
    """
    print(f"  [iK-Means] Starting intelligent clustering (max_clusters={k})")
    np.random.seed(random_state)

    X_array = X.values if hasattr(X, "values") else np.array(X)

    if max_clusters is None:
        max_clusters = k

    t = 1
    I_t = X_array.copy()
    centroids = []

    print(f"  [iK-Means] Processing {len(I_t):,} points")

    while True:
        print(f"  [iK-Means] Iteration {t}: {len(I_t):,} points remaining")

        S_t, c_t, normal_mask = anomalous_pattern_sampling(
            I_t, threshold_percentile=90, n_neighbors=n_neighbors
        )
        centroids.append(c_t)

        print(
            f"  [iK-Means] Found {len(S_t):,} anomalous points ({len(S_t)/len(I_t)*100:.1f}%)"
        )

        I_t = I_t[normal_mask]

        if len(I_t) == 0:
            print(f"  [iK-Means] All points clustered")
            break

        if len(centroids) / max_clusters >= contribution_threshold:
            print(f"  [iK-Means] Contribution threshold reached")
            break

        if t >= max_clusters:
            print(f"  [iK-Means] Maximum clusters reached")
            break

        t += 1

    centroids = np.array(centroids)
    K = len(centroids)

    print(f"  [iK-Means] Found {K} clusters, running final K-Means")

    final_labels, _ = kmeans_simple(X_array, centroids=centroids)

    print(
        f"  [iK-Means] Clustering complete. Generated {len(np.unique(final_labels))} clusters"
    )

    return final_labels
