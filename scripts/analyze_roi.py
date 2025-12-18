"""
TASK-4.3: RQ2 Execution - The "Cost of Intelligence" Curve

Answers RQ2: At what complexity threshold do Transformers justify their cost?

Analysis:
1. Bin samples by Semantic Complexity (Low/Med/High)
2. Calculate Accuracy_Gain = Acc_Transformer - Acc_TFIDF per bin
3. Calculate ROI = Accuracy_Gain / log(FLOPs_Ratio)
4. Identify "Breakeven Complexity Score"
"""

import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import DataLoaderFactory
from src.features.complexity_metrics import add_metrics_to_dataframe
from src.models.trainer import ModelTrainer
from src.models.embedder import EMBEDDINGS_DIR
from src.analysis.thresholds import (
    ThresholdScanner,
    analyze_140_word_boundary,
    DEFAULT_COSTS,
    create_complexity_bins,
    calculate_roi,
)

# Directories
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# Complexity metrics to analyze
COMPLEXITY_METRICS = [
    "word_count",
    "fog_index",
    "entity_density",
    "lexical_diversity_mtld",
]


def load_embeddings(dataset_name: str, embedding_type: str) -> Optional[np.ndarray]:
    """Load cached embeddings."""
    cache_path = EMBEDDINGS_DIR / f"{dataset_name}_{embedding_type}_embeddings.npy"
    if cache_path.exists():
        return np.load(cache_path)
    return None


def compute_per_sample_performance(
    X: np.ndarray,
    Y: np.ndarray,
    n_splits: int = 5,
) -> np.ndarray:
    """
    Compute per-sample prediction correctness using cross-validation.

    Returns:
        Array of 0/1 for each sample (1 = correct prediction)
    """
    from sklearn.model_selection import KFold
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler

    unique_values = np.unique(Y)
    is_classification = len(unique_values) <= 10

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Track correctness for each sample
    correctness = np.zeros(len(Y))
    counts = np.zeros(len(Y))

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    for train_idx, test_idx in kf.split(X_scaled):
        X_train, X_test = X_scaled[train_idx], X_scaled[test_idx]
        Y_train, Y_test = Y[train_idx], Y[test_idx]

        if is_classification:
            model = LogisticRegression(max_iter=1000, random_state=42)
            model.fit(X_train, Y_train)
            Y_pred = model.predict(X_test)
            correct = (Y_pred == Y_test).astype(float)
        else:
            model = Ridge(alpha=1.0, random_state=42)
            model.fit(X_train, Y_train)
            Y_pred = model.predict(X_test)

            errors = np.abs(Y_pred - Y_test)
            threshold = np.median(errors)
            correct = (errors <= threshold).astype(float)

        correctness[test_idx] += correct
        counts[test_idx] += 1

   
    return correctness / np.maximum(counts, 1)


def analyze_roi_for_dataset(
    dataset_name: str,
    classical_type: str = "tfidf",
    transformer_type: str = "bert-base",
    n_bins: int = 5,
    sample_size: Optional[int] = None,
) -> Dict:
    """
    Analyze ROI for a single dataset.

    Returns:
        Dictionary with:
        - threshold_results: DataFrame
        - breakeven_scores: Dict[metric, score]
        - word_boundary: DataFrame (140-word analysis)
    """
    print(f"\n{'='*60}")
    print(f"Dataset: {dataset_name}")
    print("=" * 60)

    loader = DataLoaderFactory.get_loader(dataset_name)
    df = loader.get_data()

    if sample_size and len(df) > sample_size:
        df = df.sample(sample_size, random_state=42)
        print(f"Sampled to {sample_size} rows")

    # Add complexity metrics
    if "word_count" not in df.columns:
        print("Computing complexity metrics...")
        df = add_metrics_to_dataframe(df, text_column="text", show_progress=True)

    # Load embeddings
    classical_emb = load_embeddings(dataset_name, classical_type)
    transformer_emb = load_embeddings(dataset_name, transformer_type)

    if classical_emb is None or transformer_emb is None:
        print(f"Missing embeddings for {dataset_name}")
        return None

    
    if len(classical_emb) != len(df):
        print(f"Warning: Embedding size mismatch. Skipping {dataset_name}")
        return None

    Y = df["target"].values

    
    print("Computing per-sample performance (Classical)...")
    classical_perf = compute_per_sample_performance(classical_emb, Y)

    print("Computing per-sample performance (Transformer)...")
    transformer_perf = compute_per_sample_performance(transformer_emb, Y)

    # Get cost ratio
    classical_cost = DEFAULT_COSTS.get(classical_type, 6_000_000)
    transformer_cost = DEFAULT_COSTS.get(transformer_type, 22_619_000_000)
    cost_ratio = transformer_cost / classical_cost

    print(f"Cost ratio: {cost_ratio:.0f}x")

    results = {
        "dataset": dataset_name,
        "domain": df["domain"].iloc[0] if "domain" in df.columns else dataset_name,
        "n_samples": len(df),
        "cost_ratio": cost_ratio,
        "threshold_results": [],
        "breakeven_scores": {},
        "word_boundary": None,
    }

    # Analyze each complexity metric
    scanner = ThresholdScanner()

    for metric in COMPLEXITY_METRICS:
        if metric not in df.columns:
            continue

        print(f"\nAnalyzing {metric}...")

        complexity = df[metric].values

        
        valid_mask = ~np.isnan(complexity)
        complexity_valid = complexity[valid_mask]
        classical_valid = classical_perf[valid_mask]
        transformer_valid = transformer_perf[valid_mask]

        
        metric_results = scanner.scan_threshold(
            complexity_valid,
            classical_valid,
            transformer_valid,
            complexity_metric=metric,
            classical_name=classical_type,
            transformer_name=transformer_type,
            n_bins=n_bins,
        )

        if len(metric_results) > 0:
            results["threshold_results"].append(metric_results)

            
            breakeven_bins = metric_results[metric_results["breakeven"]]
            if len(breakeven_bins) > 0:
                breakeven_score = breakeven_bins["bin_min"].min()
                results["breakeven_scores"][metric] = breakeven_score
                print(f"  Breakeven at {metric} >= {breakeven_score:.2f}")

    
    if "word_count" in df.columns:
        print("\nAnalyzing 140-word boundary...")
        word_counts = df["word_count"].values

        valid_mask = ~np.isnan(word_counts)
        results["word_boundary"] = analyze_140_word_boundary(
            word_counts[valid_mask],
            classical_perf[valid_mask],
            transformer_perf[valid_mask],
            thresholds=[50, 70, 100, 140, 200, 300],
        )

    return results


def run_full_roi_analysis(
    datasets: Optional[List[str]] = None,
    classical_type: str = "tfidf",
    transformer_type: str = "bert-base",
    sample_size: Optional[int] = 2000,
) -> Dict:
    """
    Run ROI analysis across all datasets.

    Returns:
        Dictionary with results and visualization data
    """
    if datasets is None:
        datasets = [
            "financial_phrasebank",
            "bitcoin_tweets",
            "airbnb_nyc",
            "ag_news",
        ]

    all_results = []
    all_threshold_results = []
    all_breakeven = {}
    viz_data = {}  

    for dataset_name in datasets:
        try:
            result = analyze_roi_for_dataset(
                dataset_name,
                classical_type=classical_type,
                transformer_type=transformer_type,
                sample_size=sample_size,
            )

            if result is None:
                continue

            all_results.append(result)

            
            for df in result["threshold_results"]:
                df["dataset"] = dataset_name
                all_threshold_results.append(df)

            # Store breakeven scores
            all_breakeven[dataset_name] = result["breakeven_scores"]

            # Visualization data
            if result["word_boundary"] is not None:
                viz_data[dataset_name] = {
                    "thresholds": result["word_boundary"]["threshold"].tolist(),
                    "delta_below": result["word_boundary"]["delta_below"].tolist(),
                    "delta_above": result["word_boundary"]["delta_above"].tolist(),
                }

        except Exception as e:
            print(f"Error with {dataset_name}: {e}")
            continue

    # Combine all threshold results
    if all_threshold_results:
        combined_thresholds = pd.concat(all_threshold_results, ignore_index=True)
    else:
        combined_thresholds = pd.DataFrame()

    return {
        "results": all_results,
        "threshold_df": combined_thresholds,
        "breakeven_scores": all_breakeven,
        "visualization_data": viz_data,
    }


def main():
    parser = argparse.ArgumentParser(description="RQ2: Cost of Intelligence Analysis")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Datasets to analyze",
    )
    parser.add_argument(
        "--classical",
        default="tfidf",
        help="Classical embedding type",
    )
    parser.add_argument(
        "--transformer",
        default="bert-base",
        help="Transformer embedding type",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=2000,
        help="Max samples per dataset",
    )
    args = parser.parse_args()

    print("RQ2: Cost of Intelligence Analysis")
    print("=" * 60)
    print(f"Comparing: {args.transformer} vs {args.classical}")
    print()

    analysis = run_full_roi_analysis(
        datasets=args.datasets,
        classical_type=args.classical,
        transformer_type=args.transformer,
        sample_size=args.sample_size,
    )

    # Save threshold results
    if len(analysis["threshold_df"]) > 0:
        output_file = RESULTS_DIR / "roi_thresholds.csv"
        analysis["threshold_df"].to_csv(output_file, index=False)
        print(f"\nThreshold results saved to: {output_file}")

    
    viz_file = RESULTS_DIR / "roi_visualization.json"
    with open(viz_file, "w") as f:
        json.dump(analysis["visualization_data"], f, indent=2)
    print(f"Visualization data saved to: {viz_file}")

    print("\n" + "=" * 60)
    print("ROI ANALYSIS SUMMARY")
    print("=" * 60)

    print("\nBreakeven Complexity Scores by Dataset:")
    for dataset, scores in analysis["breakeven_scores"].items():
        print(f"\n  {dataset}:")
        for metric, score in scores.items():
            print(f"    {metric}: >= {score:.2f}")

    # Patterns
    if len(analysis["threshold_df"]) > 0:
        df = analysis["threshold_df"]

        print("\n" + "-" * 60)
        print("Performance Delta by Complexity Bin:")
        print("-" * 60)

        summary = (
            df.groupby(["complexity_metric", "bin_label"])
            .agg(
                {
                    "performance_delta": "mean",
                    "roi": "mean",
                    "breakeven": "mean",
                }
            )
            .round(4)
        )
        print(summary)

        # Identify best complexity metric
        print("\n" + "-" * 60)
        print("Best Predictor of Transformer Advantage:")
        print("-" * 60)

        by_metric = df.groupby("complexity_metric").agg(
            {
                "performance_delta": ["mean", "std"],
                "breakeven": "mean",
            }
        )
        by_metric.columns = ["delta_mean", "delta_std", "breakeven_rate"]
        by_metric["signal_ratio"] = by_metric["delta_mean"] / by_metric["delta_std"]
        print(by_metric.sort_values("signal_ratio", ascending=False))


if __name__ == "__main__":
    main()


