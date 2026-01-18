import time
from utils import load_creditcard_data, standardize_features, apply_smote
from experiments import run_comparison_experiment
from experiments.compare_algorithms import print_comparison_summary


def main():

    print("\n" + "=" * 80)
    print(" " * 15 + "Credit Card Fraud Detection Experiment")
    print("=" * 80)

    total_start_time = time.time()

    # Load Data
    print("\n" + "=" * 80)
    print("DATA LOADING")
    print("=" * 80)

    try:
        X, y = load_creditcard_data("data/creditcard.csv")
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        print("'creditcard.csv' is not in the 'data/' folder")
        exit(1)

    # Preprocessing
    print("\n" + "=" * 80)
    print("STEP 2: DATA PREPROCESSING")
    print("=" * 80)

    X_scaled = standardize_features(X)

    # Apply SMOTE
    print("\n" + "=" * 80)
    print("STEP 3: APPLY SMOTE FOR BALANCED DATA")
    print("=" * 80)

    X_resampled, y_resampled = apply_smote(
        X_scaled, y, sampling_strategy=0.5, random_state=42
    )

    # Run Experiments
    print("\n" + "=" * 80)
    print("STEP 4: RUNNING COMPARISON EXPERIMENTS")
    print("=" * 80)

    experiment_start_time = time.time()

    results = run_comparison_experiment(
        X_resampled, y_resampled, k_range=(2, 5), n_runs=10, base_random_state=42
    )

    experiment_elapsed_time = time.time() - experiment_start_time

    # Print Results
    print_comparison_summary(results)

    # Final Summary
    total_elapsed_time = time.time() - total_start_time

    print("\n" + "=" * 80)
    print("CODE RUN COMPLETE")
    print("=" * 80)
    print(f"Total experiment time: {experiment_elapsed_time:.2f}s")
    print(f"Total execution time: {total_elapsed_time:.2f}s")
    print("=" * 80)


if __name__ == "__main__":
    main()
