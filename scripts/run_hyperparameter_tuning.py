"""
Hyperparameter Tuning Experiments

Runs grid search / random search on different embedding types and domains.
Tracks loss curves, training times, and hyperparameter effects.
"""

import sys
import argparse
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import DataLoaderFactory
from src.models.embedder import EmbedderFactory, EMBEDDINGS_DIR
from src.models.hyperparameter_tuning import (
    HyperparameterTuner,
    TuningResult,
    plot_loss_curves,
    plot_hyperparameter_effects,
    plot_hyperparameter_heatmap,
    generate_tuning_report,
)

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"


def run_tuning_experiment(
    dataset_name: str,
    embedding_type: str,
    model_types: list = ["ridge", "logistic", "xgboost"],
    sample_size: int = 2000,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Run hyperparameter tuning for a specific dataset and embedding type.
    
    Args:
        dataset_name: Name of the dataset
        embedding_type: Type of embedding
        model_types: List of model types to tune
        sample_size: Number of samples to use
        verbose: Print progress
        
    Returns:
        DataFrame with all tuning results
    """
    
    print(f"\n{'='*70}")
    print(f"HYPERPARAMETER TUNING: {dataset_name} + {embedding_type}")
    print(f"{'='*70}")
    
    loader = DataLoaderFactory.get_loader(dataset_name)
    df = loader.get_data()
    
    if len(df) > sample_size:
        df = df.sample(sample_size, random_state=42)
    
    texts = df["text"].tolist()
    y = df["target"].values
    
    unique_targets = np.unique(y)
    if len(unique_targets) <= 10 and np.all(unique_targets == unique_targets.astype(int)):
        task_type = "classification"
        y = y.astype(int)
    else:
        task_type = "regression"
    
    print(f"Task type: {task_type}")
    print(f"Samples: {len(df)}")
    
    embedder = EmbedderFactory.get_embedder(embedding_type)
    X = embedder.generate(texts, dataset_name)
    print(f"Embedding shape: {X.shape}")
    
    # Initialize tuner
    tuner = HyperparameterTuner(n_splits=5, random_state=42, verbose=verbose)
    
    all_results = []
    
    for model_type in model_types:
        if task_type == "regression" and model_type == "logistic":
            continue
        if task_type == "classification" and model_type == "ridge":
            continue
        
        print(f"\n--- Tuning {model_type} ---")
        
        # Define parameter grid based on model type
        if model_type == "ridge":
            param_grid = {
                "alpha": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0],
            }
        elif model_type == "logistic":
            param_grid = {
                "C": [0.001, 0.01, 0.1, 1.0, 10.0],
                "max_iter": [500, 1000, 2000],
            }
        elif model_type == "xgboost":
            param_grid = {
                "n_estimators": [50, 100, 200],
                "max_depth": [3, 5, 7],
                "learning_rate": [0.01, 0.1, 0.3],
            }
        else:
            continue
        
        try:
            results = tuner.grid_search(
                X, y,
                model_type=model_type,
                task_type=task_type,
                param_grid=param_grid,
                track_loss=True,
            )
            
            for r in results:
                r.config.params["dataset"] = dataset_name
                r.config.params["embedding"] = embedding_type
            
            all_results.extend(results)
            
        except Exception as e:
            print(f"Error with {model_type}: {e}")
    
    return tuner.to_dataframe(), all_results


def analyze_results(
    results_df: pd.DataFrame,
    results_list: list,
    dataset_name: str,
    embedding_type: str,
):
    """Analyze and visualize tuning results."""
    
    prefix = f"{dataset_name}_{embedding_type}"
    
    report = generate_tuning_report(
        results_list,
        output_path=RESULTS_DIR / f"{prefix}_tuning_report.txt",
    )
    print(report)
    
    # Plot loss curves
    if any(r.train_losses for r in results_list):
        plot_loss_curves(
            results_list,
            title=f"Loss Curves: {dataset_name} + {embedding_type}",
            save_path=FIGURES_DIR / f"{prefix}_loss_curves.png",
        )
    
    # Plot hyperparameter effects
    params_that_vary = set()
    for r in results_list:
        for k, v in r.config.params.items():
            if k not in ["dataset", "embedding"]:
                params_that_vary.add(k)
    
    for param in params_that_vary:
        plot_hyperparameter_effects(
            results_list,
            param_name=param,
            title=f"Effect of {param}: {dataset_name}",
            save_path=FIGURES_DIR / f"{prefix}_effect_{param}.png",
        )
    
    results_df.to_csv(
        RESULTS_DIR / f"{prefix}_tuning_results.csv",
        index=False,
    )


def run_full_tuning_analysis(
    datasets: list = None,
    embeddings: list = None,
    sample_size: int = 2000,
):
    """Run tuning across multiple datasets and embeddings."""
    
    if datasets is None:
        datasets = ["financial_phrasebank", "airbnb_nyc"]
    
    if embeddings is None:
        embeddings = ["tfidf", "bert-base", "sbert"]
    
    all_results = []
    
    for dataset in datasets:
        for embedding in embeddings:
            try:
                results_df, results_list = run_tuning_experiment(
                    dataset_name=dataset,
                    embedding_type=embedding,
                    sample_size=sample_size,
                )
                
                results_df["dataset"] = dataset
                results_df["embedding"] = embedding
                all_results.append(results_df)
                
                analyze_results(results_df, results_list, dataset, embedding)
                
            except Exception as e:
                print(f"Error with {dataset}/{embedding}: {e}")
    
    if all_results:
        combined_df = pd.concat(all_results, ignore_index=True)
        combined_df.to_csv(RESULTS_DIR / "all_tuning_results.csv", index=False)
        print(f"\nCombined results saved to {RESULTS_DIR / 'all_tuning_results.csv'}")
        
        print("\n" + "="*70)
        print("TUNING SUMMARY")
        print("="*70)
        
        summary = combined_df.groupby(["dataset", "embedding", "model_type"]).agg({
            "cv_mean": ["max", "mean"],
            "train_time_seconds": "mean",
        }).round(4)
        print(summary)
    
    return combined_df if all_results else None


def main():
    parser = argparse.ArgumentParser(description="Run hyperparameter tuning experiments")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["financial_phrasebank", "airbnb_nyc"],
        help="Datasets to tune on",
    )
    parser.add_argument(
        "--embeddings",
        nargs="+",
        default=["tfidf", "sbert"],
        help="Embedding types to use",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=2000,
        help="Number of samples per dataset",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick mode with reduced grid",
    )
    
    args = parser.parse_args()
    
    print(f"Starting hyperparameter tuning at {datetime.now()}")
    print(f"Datasets: {args.datasets}")
    print(f"Embeddings: {args.embeddings}")
    print(f"Sample size: {args.sample_size}")
    
    run_full_tuning_analysis(
        datasets=args.datasets,
        embeddings=args.embeddings,
        sample_size=args.sample_size,
    )
    
    print(f"\nCompleted at {datetime.now()}")


if __name__ == "__main__":
    main()

