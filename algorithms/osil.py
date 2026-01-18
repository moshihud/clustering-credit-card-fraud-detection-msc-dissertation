"""
OSil Algorithm
"""

import numpy as np
from sklearn.cluster import KMeans


def calculate_a(i, data, labels):
    """Calculate a(i): average distance from point i to other points in same cluster"""
    my_cluster = labels[i]
    same_cluster_indices = np.where(labels == my_cluster)[0]
    same_cluster_indices = same_cluster_indices[same_cluster_indices != i]

    if len(same_cluster_indices) == 0:
        return 0

    distances = [np.linalg.norm(data[i] - data[j]) for j in same_cluster_indices]
    return np.mean(distances)


def calculate_b(i, data, labels):
    """Calculate b(i): average distance from point i to points in nearest other cluster"""
    my_cluster = labels[i]
    unique_clusters = np.unique(labels)
    other_clusters = unique_clusters[unique_clusters != my_cluster]

    if len(other_clusters) == 0:
        return 0

    min_avg_distance = float("inf")

    for other_cluster in other_clusters:
        other_cluster_indices = np.where(labels == other_cluster)[0]
        distances = [np.linalg.norm(data[i] - data[j]) for j in other_cluster_indices]
        avg_distance = np.mean(distances)

        if avg_distance < min_avg_distance:
            min_avg_distance = avg_distance

    return min_avg_distance


def calculate_silhouette_score(i, data, labels):
    """Calculate silhouette score for point i"""
    my_cluster = labels[i]
    cluster_size = np.sum(labels == my_cluster)

    if cluster_size == 1:
        return 0

    a_i = calculate_a(i, data, labels)
    b_i = calculate_b(i, data, labels)

    if a_i == 0 and b_i == 0:
        return 0

    s_i = (b_i - a_i) / max(a_i, b_i)
    return s_i


def calculate_average_silhouette_width(data, labels):
    """Calculate Average Silhouette Width (ASW)"""
    n = len(data)
    silhouette_scores = [calculate_silhouette_score(i, data, labels) for i in range(n)]
    asw = np.mean(silhouette_scores)
    return asw, silhouette_scores


def osil_algorithm(data, k, max_iterations=10):
    """OSil algorithm core implementation - FAST VERSION"""
    n = len(data)

    # Initialize with k-means
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(data)

    best_asw, _ = calculate_average_silhouette_width(data, labels)
    best_labels = labels.copy()

    no_improvement_count = 0

    for iteration in range(max_iterations):
        improved = False

        # Try only a subset of points per iteration for speed
        points_to_try = min(n, 50)  # Try only 50 points per iteration
        point_indices = np.random.choice(n, points_to_try, replace=False)

        for i in point_indices:
            current_cluster = labels[i]
            current_asw = best_asw
            best_cluster = current_cluster

            for new_cluster in range(k):
                if new_cluster == current_cluster:
                    continue

                labels[i] = new_cluster
                new_asw, _ = calculate_average_silhouette_width(data, labels)

                if new_asw > current_asw:
                    current_asw = new_asw
                    best_cluster = new_cluster
                    improved = True

            labels[i] = best_cluster

            if improved:
                best_asw = current_asw
                best_labels = labels.copy()

        if not improved:
            no_improvement_count += 1
            if no_improvement_count >= 2:  # Stop after 2 iterations with no improvement
                break
        else:
            no_improvement_count = 0

    return best_labels, best_asw


def osil(X, y, k, sample_size=350, random_state=42):
    """
    Run OSil (Optimized Silhouette) clustering - BALANCED VERSION

    Note: OSil is computationally expensive, so we sample the data
    """
    print(f"  [OSil] Starting OSil clustering with k={k}")
    print(f"  [OSil] BALANCED mode: sample of {sample_size:,} points, 10 iterations")

    np.random.seed(random_state)

    X_array = X.values if hasattr(X, "values") else np.array(X)

    # Always sample for speed (OSil is extremely slow)
    sample_size = min(sample_size, len(X_array))
    sample_idx = np.random.choice(len(X_array), sample_size, replace=False)
    X_sample = X_array[sample_idx]

    print(f"  [OSil] Running OSil on {sample_size} samples (max 10 iterations)...")
    labels_sample, asw = osil_algorithm(X_sample, k, max_iterations=10)

    print(f"  [OSil] Sample ASW: {asw:.4f}")
    print(f"  [OSil] Assigning all {len(X_array):,} points to nearest cluster...")

    # Get centroids from sample
    centroids = np.array([X_sample[labels_sample == i].mean(axis=0) for i in range(k)])

    # Assign all points to nearest centroid (fast)
    distances = np.sum(
        (X_array[:, np.newaxis, :] - centroids[np.newaxis, :, :]) ** 2, axis=2
    )
    labels = np.argmin(distances, axis=1)

    print(f"  [OSil] Clustering complete. Generated {len(np.unique(labels))} clusters")

    return labels
