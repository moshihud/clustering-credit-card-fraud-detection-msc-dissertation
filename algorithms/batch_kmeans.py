import numpy as np
from multiprocessing import Pool, cpu_count
from scipy import stats


def calculate_batch_size(
    n, k, alpha=0.05, r=0.08, max_batches=20, min_batch_ratio=0.02
):
    """
    Calculate optimal batch size for parallel batch K-means
    """
    # Statistical formula for batch size
    nu_alpha = stats.norm.ppf(1 - alpha / 2)
    q = (nu_alpha * k**2) / (r**2)
    q = min(int(q), n)

    # Enforce minimum batch size to prevent too many batches
    min_batch_size = max(int(n * min_batch_ratio), n // max_batches)
    q = max(q, min_batch_size)

    # Limit number of batches
    num_batches = n // q
    if num_batches > max_batches:
        q = n // max_batches
        num_batches = max_batches

    print(f"    [Batch K-Means] Calculated batch size: {q:,} ({num_batches} batches)")

    return q


def _cluster_single_batch(args):
    """
    Helper function to cluster a single batch (used by multiprocessing)
    """
    batch, k, seed = args
    np.random.seed(seed)

    # Initialize centroids randomly from batch
    idx = np.random.choice(batch.shape[0], k, replace=False)
    centroids = batch[idx]

    # Run K-means on this batch
    max_iter = 100
    for iteration in range(max_iter):
        # Assign points to nearest centroid
        distances = np.sum(
            (batch[:, np.newaxis, :] - centroids[np.newaxis, :, :]) ** 2, axis=2
        )
        labels = np.argmin(distances, axis=1)

        # Update centroids
        new_centroids = []
        for i in range(k):
            cluster_points = batch[labels == i]
            if len(cluster_points) > 0:
                new_centroids.append(cluster_points.mean(axis=0))
            else:
                new_centroids.append(centroids[i])
        new_centroids = np.array(new_centroids)

        # Check convergence
        if np.allclose(centroids, new_centroids):
            break

        centroids = new_centroids

    return centroids


def parallel_batch_kmeans_core(X, k, batch_size, n_jobs=None, random_state=42):
    """
    Core parallel batch K-means algorithm
    """
    n = X.shape[0]

    # Split data into batches
    num_batches = n // batch_size
    batches = [X[i * batch_size : (i + 1) * batch_size] for i in range(num_batches)]
    if n % batch_size != 0:
        batches.append(X[num_batches * batch_size :])

    print(f"    [Batch K-Means] Processing {len(batches)} batches in parallel...")

    # Determine number of processes
    if n_jobs is None:
        n_jobs = cpu_count()

    # Cluster each batch in parallel
    with Pool(processes=n_jobs) as pool:
        batch_centroids = pool.map(
            _cluster_single_batch,
            [(batch, k, random_state + i) for i, batch in enumerate(batches)],
        )

    print(
        f"    [Batch K-Means] Batch clustering complete. Combining {len(batch_centroids)} centroid sets..."
    )

    # Combine all batch centroids
    combined_centroids = np.vstack(batch_centroids)

    # Run final K-means on combined centroids to get k final centroids
    print(
        f"    [Batch K-Means] Running final K-means on {len(combined_centroids)} combined centroids..."
    )
    np.random.seed(random_state)
    idx = np.random.choice(combined_centroids.shape[0], k, replace=False)
    final_centroids = combined_centroids[idx]

    max_iter = 100
    for iteration in range(max_iter):
        # Assign combined centroids to nearest final centroid
        distances = np.sum(
            (combined_centroids[:, np.newaxis, :] - final_centroids[np.newaxis, :, :])
            ** 2,
            axis=2,
        )
        labels = np.argmin(distances, axis=1)

        # Update final centroids
        new_centroids = []
        for i in range(k):
            cluster_points = combined_centroids[labels == i]
            if len(cluster_points) > 0:
                new_centroids.append(cluster_points.mean(axis=0))
            else:
                new_centroids.append(final_centroids[i])
        new_centroids = np.array(new_centroids)

        # Check convergence
        if np.allclose(final_centroids, new_centroids):
            break

        final_centroids = new_centroids

    print(
        f"    [Batch K-Means] Final centroids computed. Assigning all {n:,} points..."
    )

    # Assign all original points to final centroids
    distances = np.sum(
        (X[:, np.newaxis, :] - final_centroids[np.newaxis, :, :]) ** 2, axis=2
    )
    final_labels = np.argmin(distances, axis=1)

    return final_labels, final_centroids


def batch_kmeans(
    X,
    y,
    k,
    batch_size=None,
    n_jobs=None,
    random_state=42,
    alpha=0.05,
    r=0.08,
    max_batches=20,
):
    """
    Run Parallel Batch K-Means clustering

    Main API function following the standard pattern.
    Automatically calculates batch size if not provided.

    """
    print(f"  [Parallel Batch K-Means] Starting clustering with k={k}")

    # Convert to numpy array if needed
    X_array = X.values if hasattr(X, "values") else np.array(X)
    n = X_array.shape[0]

    print(
        f"  [Parallel Batch K-Means] Processing {n:,} samples with {X_array.shape[1]} features"
    )

    # Calculate batch size if not provided
    if batch_size is None:
        batch_size = calculate_batch_size(
            n, k, alpha=alpha, r=r, max_batches=max_batches
        )
    else:
        print(f"    [Batch K-Means] Using provided batch size: {batch_size:,}")

    # Run parallel batch K-means
    labels, centroids = parallel_batch_kmeans_core(
        X_array, k, batch_size, n_jobs=n_jobs, random_state=random_state
    )

    print(
        f"  [Parallel Batch K-Means] Clustering complete. Generated {len(np.unique(labels))} clusters"
    )

    return labels
