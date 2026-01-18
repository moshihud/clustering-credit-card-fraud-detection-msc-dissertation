"""
FOSil Algorithm (Fast Optimized Silhouette)
Combines sampling with OSil for better performance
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


def calculate_silhouette_score_point(i, data, labels):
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
    silhouette_scores = [
        calculate_silhouette_score_point(i, data, labels) for i in range(n)
    ]
    asw = np.mean(silhouette_scores)
    return asw, silhouette_scores


def osil_algorithm(data, k, max_iterations=10):
    """OSil algorithm"""
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(data)

    best_asw, _ = calculate_average_silhouette_width(data, labels)
    best_labels = labels.copy()

    no_improvement_count = 0

    for iteration in range(max_iterations):
        improved = False

        # Try only subset of points for speed
        points_to_try = min(len(data), 30)
        point_indices = np.random.choice(len(data), points_to_try, replace=False)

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
            if no_improvement_count >= 2:
                break
        else:
            no_improvement_count = 0

    return best_labels, best_asw


def fosil_algorithm(data, k, n_s=200, M=2, max_osil_iterations=10):
    """
    FOSil algorithm
    """
    n = len(data)

    print(f"  [FOSil] BALANCED mode: Drawing {M} samples of size {n_s}")

    best_S_bar = -np.inf
    best_S = None
    best_labels_S = None

    for m in range(M):
        S_m_indices = np.random.choice(n, size=n_s, replace=True)
        S_m_data = data[S_m_indices]

        labels_S_m, S_bar_m = osil_algorithm(
            S_m_data, k, max_iterations=max_osil_iterations
        )

        print(f"  [FOSil] Sample {m+1}/{M}: ASW = {S_bar_m:.4f}")

        if S_bar_m > best_S_bar:
            best_S_bar = S_bar_m
            best_S = S_m_indices.copy()
            best_labels_S = labels_S_m.copy()

    print(f"  [FOSil] Best sample ASW: {best_S_bar:.4f}")
    print(f"  [FOSil] Using fast nearest-centroid assignment for remaining points...")

    # FAST VERSION: Just use nearest centroid instead of slow ASW recalculation
    # Get centroids from best sample
    sample_data = data[best_S]
    centroids = np.array(
        [sample_data[best_labels_S == r].mean(axis=0) for r in range(k)]
    )

    # Assign all points to nearest centroid (vectorized - FAST!)
    distances = np.sum(
        (data[:, np.newaxis, :] - centroids[np.newaxis, :, :]) ** 2, axis=2
    )
    C_k = np.argmin(distances, axis=1)

    S_bar_k, _ = calculate_average_silhouette_width(data, C_k)
    print(f"  [FOSil] Final ASW: {S_bar_k:.4f}")

    return C_k, S_bar_k


def fosil(X, y, k, sample_size=400, n_s=200, M=2, random_state=42):
    """
    Run FOSil (Fast Optimized Silhouette) clustering 
    """
    print(f"  [FOSil] Starting FOSil clustering with k={k}")
    np.random.seed(random_state)

    X_array = X.values if hasattr(X, "values") else np.array(X)

    # Use balanced sample size
    sample_size = min(sample_size, len(X_array))
    print(f"  [FOSil] Using {sample_size:,} points (n_s={n_s}, M={M})")

    sample_idx = np.random.choice(len(X_array), sample_size, replace=False)
    X_sample = X_array[sample_idx]

    labels_sample, asw = fosil_algorithm(
        X_sample, k, n_s=n_s, M=M, max_osil_iterations=10
    )

    # Assign all points to nearest cluster (fast)
    print(f"  [FOSil] Assigning all {len(X_array):,} points to nearest cluster...")
    centroids = np.array([X_sample[labels_sample == i].mean(axis=0) for i in range(k)])
    distances = np.sum(
        (X_array[:, np.newaxis, :] - centroids[np.newaxis, :, :]) ** 2, axis=2
    )
    labels = np.argmin(distances, axis=1)

    print(f"  [FOSil] Clustering complete. Generated {len(np.unique(labels))} clusters")

    return labels
