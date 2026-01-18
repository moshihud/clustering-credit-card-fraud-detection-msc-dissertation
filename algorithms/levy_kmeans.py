"""
LK-Means Algorithm (Levy Flight Enhanced K-Means)
"""

import numpy as np
from scipy.special import gamma as gamma_func


def _generate_levy_step(gamma_val, dimensions):
    """Generate Levy flight step using Mantegna's algorithm"""
    numerator = gamma_func(1 + gamma_val) * np.sin(np.pi * gamma_val / 2)
    denominator = (
        gamma_func((1 + gamma_val) / 2) * gamma_val * (2 ** ((gamma_val - 1) / 2))
    )
    sigma_rho = (numerator / denominator) ** (1 / gamma_val)

    rho = np.random.normal(0, sigma_rho, dimensions)
    v = np.random.normal(0, 1, dimensions)

    step = rho / (np.abs(v) ** (1 / gamma_val))

    return step


def calculate_mse(data, labels, centers):
    """Calculate Mean Squared Error for clustering"""
    mse = 0
    for i in range(len(centers)):
        cluster_points = data[labels == i]
        if len(cluster_points) > 0:
            mse += np.sum((cluster_points - centers[i]) ** 2)
    return mse / len(data)


def lk_means_core(
    data, k, mu=0.90, alpha=0.50, beta=0.95, gamma=1.5, max_iter=100, tol=1e-7
):
    """Core LK-Means algorithm"""
    n_samples, n_dimensions = data.shape

    # Initialize centroids
    initial_indices = np.random.choice(n_samples, k, replace=False)
    centers = data[initial_indices].copy()

    # Initialize search boundary
    b = data.max(axis=0) - data.min(axis=0)

    prev_mse = float("inf")

    for iteration in range(max_iter):
        # Assignment step
        distances = np.sqrt(
            ((data[:, np.newaxis, :] - centers[np.newaxis, :, :]) ** 2).sum(axis=2)
        )
        labels = np.argmin(distances, axis=1)

        # Calculate MSE
        current_mse = calculate_mse(data, labels, centers)

        # Check convergence
        if iteration > 0:
            re_error = abs(prev_mse - current_mse) / (current_mse + 1e-10)
            if re_error < tol:
                break

        prev_mse = current_mse

        # Update step with Levy Flight
        new_centers = np.zeros_like(centers)

        for i in range(k):
            points_in_cluster = data[labels == i]

            if len(points_in_cluster) == 0:
                # Reinitialize empty cluster to a random data point
                new_centers[i] = data[np.random.choice(n_samples)]
                continue

            mean_position = np.mean(points_in_cluster, axis=0)

            # Generate Levy Flight perturbation
            a = beta * b
            # Ensure a and b are arrays - generate element-wise uniform random
            rand_ab = np.array(
                [
                    np.random.uniform(a[j], b[j]) if b[j] > a[j] else b[j]
                    for j in range(n_dimensions)
                ]
            )
            rand_direction = np.sign(np.random.rand(n_dimensions) - 0.5)
            levy_step = _generate_levy_step(gamma, n_dimensions)

            # Clip levy_step to prevent extreme values
            levy_step = np.clip(levy_step, -10, 10)

            theta = rand_ab * mu * rand_direction * levy_step
            new_centers[i] = mean_position + theta

        centers = new_centers
        b = alpha * b

        # Prevent b from becoming too small
        b = np.maximum(b, 1e-6)

        if (iteration + 1) % 20 == 0:
            print(
                f"    [LK-Means] Iteration {iteration+1}/{max_iter}, MSE: {current_mse:.6f}"
            )

    # Final assignment
    distances = np.sqrt(
        ((data[:, np.newaxis, :] - centers[np.newaxis, :, :]) ** 2).sum(axis=2)
    )
    labels = np.argmin(distances, axis=1)

    return labels, centers


def levy_kmeans(X, y, k, random_state=42):
    """
    Run LK-Means (Levy Flight K-Means) clustering
    """
    print(f"  [LK-Means] Starting Levy Flight K-Means with k={k}")
    np.random.seed(random_state)

    X_array = X.values if hasattr(X, "values") else np.array(X)

    labels, centers = lk_means_core(
        X_array, k=k, mu=0.90, alpha=0.50, beta=0.95, gamma=1.5, max_iter=100, tol=1e-7
    )

    print(
        f"  [LK-Means] Clustering complete. Generated {len(np.unique(labels))} clusters"
    )

    return labels
