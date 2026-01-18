"""
Compare All Clustering Algorithms
Runs all algorithms with k=2 to k=5 and compares ARI scores
Multiple runs for statistical validity
"""

import numpy as np
import time


from algorithms import (
    standard_kmeans,
    batch_kmeans,
    intelligent_kmeans,
    levy_kmeans,
    osil,
    fosil,
)
from utils import calculate_ari


def run_comparison_experiment(X, y, k_range=(2, 5), n_runs=10, base_random_state=42):
    print("\n" + "=" * 80)
    print("CLUSTERING ALGORITHMS COMPARISON EXPERIMENT")
    print("=" * 80)
    print(f"Dataset size: {len(X):,} samples")
    print(f"Number of features: {X.shape[1] if hasattr(X, 'shape') else len(X[0])}")
    print(f"K range: {k_range[0]} to {k_range[1]}")
    print(f"Number of runs per (algorithm, k): {n_runs}")
    print(f"Total experiments: {(k_range[1]-k_range[0]+1)*n_runs} runs per algorithm")
    print("=" * 80)

    algorithms = [
        ("Standard K-Means", standard_kmeans),
        ("Parallel Batch K-Means", batch_kmeans),
        ("Intelligent K-Means", intelligent_kmeans),
        ("Levy K-Means", levy_kmeans),
        ("OSil", osil),
        ("FOSil", fosil),
    ]

    k_values = range(k_range[0], k_range[1] + 1)
    results = {}

    for algo_name, algo_func in algorithms:
        print(f"\n{'='*80}")
        print(f"ALGORITHM: {algo_name}")
        print(f"{'='*80}")

        results[algo_name] = {}

        for k in k_values:
            print(f"\n[{algo_name}] Running with k={k} ({n_runs} runs)")
            print("-" * 80)

            ari_scores = []
            times = []
            cluster_counts = []

            try:
                for run in range(n_runs):
                    run_seed = base_random_state + run

                    print(
                        f"  Run {run+1}/{n_runs} (seed={run_seed})...",
                        end=" ",
                        flush=True,
                    )

                    start_time = time.time()

                    # Run algorithm
                    labels = algo_func(X, y, k, random_state=run_seed)

                    elapsed_time = time.time() - start_time

                    # Calculate ARI
                    ari_score = calculate_ari(y, labels)
                    n_clusters = len(np.unique(labels))

                    # Store run results
                    ari_scores.append(ari_score)
                    times.append(elapsed_time)
                    cluster_counts.append(n_clusters)

                    print(
                        f"ARI={ari_score:.4f}, Time={elapsed_time:.2f}s, Clusters={n_clusters}"
                    )

                # Calculate statistics
                mean_ari = np.mean(ari_scores)
                std_ari = np.std(ari_scores)
                min_ari = np.min(ari_scores)
                max_ari = np.max(ari_scores)

                mean_time = np.mean(times)
                mean_clusters = np.mean(cluster_counts)

                # Store results
                results[algo_name][k] = {
                    "mean_ARI": mean_ari,
                    "std_ARI": std_ari,
                    "min_ARI": min_ari,
                    "max_ARI": max_ari,
                    "all_ARIs": ari_scores,
                    "mean_time": mean_time,
                    "all_times": times,
                    "mean_clusters": mean_clusters,
                    "all_clusters": cluster_counts,
                    "n_runs": n_runs,
                }

                print(f"\n[{algo_name}] k={k} SUMMARY:")
                print(
                    f"  ARI: {mean_ari:.6f} ± {std_ari:.6f} (min: {min_ari:.6f}, max: {max_ari:.6f})"
                )
                print(f"  Time: {mean_time:.2f}s average")
                print(f"  Clusters: {mean_clusters:.1f} average")

            except Exception as e:
                print(f"\n[{algo_name}] ERROR with k={k}: {str(e)}")
                import traceback

                traceback.print_exc()
                results[algo_name][k] = {
                    "mean_ARI": None,
                    "std_ARI": None,
                    "min_ARI": None,
                    "max_ARI": None,
                    "all_ARIs": [],
                    "mean_time": None,
                    "all_times": [],
                    "mean_clusters": None,
                    "all_clusters": [],
                    "n_runs": 0,
                    "error": str(e),
                }

    return results


def print_comparison_summary(results):
    print("\n" + "=" * 100)
    print("EXPERIMENT RESULTS SUMMARY (Multiple Runs)")
    print("=" * 100)

    # Get all k values
    first_algo = list(results.keys())[0]
    k_values = sorted(results[first_algo].keys())

    print(
        f"\n{'Algorithm':<25} {'k':<5} {'Mean ARI ± Std':<25} {'Min ARI':<12} {'Max ARI':<12} {'Avg Time(s)':<12}"
    )
    print("-" * 100)

    for algo_name in results.keys():
        for k in k_values:
            result = results[algo_name][k]

            if "error" in result:
                mean_ari_str = "ERROR"
                min_ari_str = "-"
                max_ari_str = "-"
                time_str = "-"
            else:
                if result["mean_ARI"] is not None:
                    mean_ari_str = f"{result['mean_ARI']:.6f} ± {result['std_ARI']:.6f}"
                    min_ari_str = f"{result['min_ARI']:.6f}"
                    max_ari_str = f"{result['max_ARI']:.6f}"
                    time_str = f"{result['mean_time']:.2f}"
                else:
                    mean_ari_str = "N/A"
                    min_ari_str = "N/A"
                    max_ari_str = "N/A"
                    time_str = "N/A"

            print(
                f"{algo_name:<25} {k:<5} {mean_ari_str:<25} {min_ari_str:<12} {max_ari_str:<12} {time_str:<12}"
            )

    print("-" * 100)

    # Find best ARI for each k (based on mean ARI)
    print("\n" + "=" * 80)
    print("BEST ALGORITHM BY K VALUE (Based on Mean ARI)")
    print("=" * 80)

    for k in k_values:
        best_algo = None
        best_mean_ari = -1
        best_std_ari = 0

        for algo_name in results.keys():
            result = results[algo_name][k]
            if result["mean_ARI"] is not None and result["mean_ARI"] > best_mean_ari:
                best_mean_ari = result["mean_ARI"]
                best_std_ari = result["std_ARI"]
                best_algo = algo_name

        if best_algo:
            print(
                f"k={k}: {best_algo} (Mean ARI={best_mean_ari:.6f} ± {best_std_ari:.6f})"
            )
        else:
            print(f"k={k}: No successful results")

    # Find overall best (based on mean ARI)
    print("\n" + "=" * 80)
    print("OVERALL BEST RESULT (Highest Mean ARI)")
    print("=" * 80)

    best_overall_algo = None
    best_overall_k = None
    best_overall_mean_ari = -1
    best_overall_std_ari = 0

    for algo_name in results.keys():
        for k in k_values:
            result = results[algo_name][k]
            if (
                result["mean_ARI"] is not None
                and result["mean_ARI"] > best_overall_mean_ari
            ):
                best_overall_mean_ari = result["mean_ARI"]
                best_overall_std_ari = result["std_ARI"]
                best_overall_algo = algo_name
                best_overall_k = k

    if best_overall_algo:
        result = results[best_overall_algo][best_overall_k]
        print(f"Algorithm: {best_overall_algo}")
        print(f"k: {best_overall_k}")
        print(f"Mean ARI: {result['mean_ARI']:.6f} ± {result['std_ARI']:.6f}")
        print(f"Min ARI: {result['min_ARI']:.6f}")
        print(f"Max ARI: {result['max_ARI']:.6f}")
        print(f"Average Time: {result['mean_time']:.2f}s")
        print(f"Number of runs: {result['n_runs']}")
    else:
        print("No successful results found")

    print("=" * 80)
