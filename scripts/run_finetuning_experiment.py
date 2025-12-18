"""
Fine-tuning vs Frozen Embeddings Experiment

Compares three approaches across domains:
1. TF-IDF + Logistic Regression (baseline)
2. SBERT (frozen) + Logistic Regression
3. DistilBERT (fine-tuned) end-to-end

Tests hypothesis: Fine-tuning helps transformers adapt to domain-specific
vocabulary (e.g., crypto slang), potentially closing the performance gap.
"""

import sys
import os
import argparse
from pathlib import Path
from datetime import datetime
from typing import List, Optional
import warnings
warnings.filterwarnings("ignore")

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import DataLoaderFactory
from src.features.complexity_metrics import add_metrics_to_dataframe
from src.models.finetuner import compare_methods

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


EXPERIMENT_CONFIG = {
    "datasets": {
        "financial_phrasebank": {
            "task": "classification",
            "domain": "finance",
        },
        "bitcoin_tweets": {
            "task": "classification",
            "domain": "crypto",
        },
        "airbnb_nyc": {
            "task": "regression",
            "domain": "real_estate",
        },
    },
    "fog_bins": 3,  # Low, Medium, High 
}


def run_finetuning_experiment(
    dataset_name: str,
    sample_size: int = 1000,
    include_fog_bins: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Run fine-tuning comparison for a single dataset.
    
    Args:
        dataset_name: Name of dataset
        sample_size: Number of samples (fine-tuning is expensive)
        include_fog_bins: Whether to run per-fog-bin experiments
        verbose: Print progress
        
    Returns:
        DataFrame with results
    """
    config = EXPERIMENT_CONFIG["datasets"].get(dataset_name)
    if not config:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    task_type = config["task"]
    domain = config["domain"]
    
    print(f"\n{'#'*60}")
    print(f"# DATASET: {dataset_name.upper()} ({domain})")
    print(f"# Task: {task_type}")
    print(f"{'#'*60}")
    
    loader = DataLoaderFactory.get_loader(dataset_name)
    df = loader.get_data()
    
    if len(df) > sample_size:
        df = df.sample(sample_size, random_state=42).reset_index(drop=True)
        print(f"Sampled to {len(df)} samples")
    else:
        print(f"Using all {len(df)} samples")
    
    # Compute fog index
    if "fog_index" not in df.columns:
        print("Computing Fog Index...")
        df = add_metrics_to_dataframe(df, text_column="text", include_entities=False, show_progress=verbose)
    
    all_results = []
    
    # Run overall comparison (no binning)
    print("\n" + "="*50)
    print("OVERALL COMPARISON (all data)")
    print("="*50)
    
    texts = df["text"].tolist()
    labels = df["target"].values
    
    results_df = compare_methods(
        texts, labels,
        task_type=task_type,
        dataset_name=dataset_name,
        fog_bin="ALL",
        fog_mean=df["fog_index"].mean(),
        verbose=verbose,
    )
    results_df["domain"] = domain
    all_results.append(results_df)
    
    if include_fog_bins:
        print("\n" + "="*50)
        print("PER-FOG-BIN COMPARISON")
        print("="*50)
        
        try:
            df["fog_bin"] = pd.qcut(
                df["fog_index"],
                q=EXPERIMENT_CONFIG["fog_bins"],
                labels=["Low", "Medium", "High"],
                duplicates="drop",
            )
        except ValueError:
            df["fog_bin"] = pd.cut(
                df["fog_index"],
                bins=EXPERIMENT_CONFIG["fog_bins"],
                labels=["Low", "Medium", "High"],
            )
        
        for bin_label in df["fog_bin"].dropna().unique():
            mask = df["fog_bin"] == bin_label
            n_samples = mask.sum()
            
            if n_samples < 100:
                print(f"\nSkipping {bin_label}: only {n_samples} samples")
                continue
            
            print(f"\n--- Fog Index Bin: {bin_label} (n={n_samples}) ---")
            
            bin_texts = df.loc[mask, "text"].tolist()
            bin_labels = df.loc[mask, "target"].values
            bin_fog_mean = df.loc[mask, "fog_index"].mean()
            
            bin_results = compare_methods(
                bin_texts, bin_labels,
                task_type=task_type,
                dataset_name=dataset_name,
                fog_bin=bin_label,
                fog_mean=bin_fog_mean,
                verbose=verbose,
            )
            bin_results["domain"] = domain
            all_results.append(bin_results)
    
    return pd.concat(all_results, ignore_index=True)


def analyze_results(results_df: pd.DataFrame) -> None:
    """Print analysis of fine-tuning results."""
    print("\n" + "="*70)
    print("FINE-TUNING COMPARISON ANALYSIS")
    print("="*70)
    
    # Group by dataset and method
    for dataset in results_df["dataset"].unique():
        dataset_df = results_df[results_df["dataset"] == dataset]
        
        print(f"\n{dataset.upper()}:")
        print("-"*50)
        
        # Get results
        overall = dataset_df[dataset_df["fog_bin"] == "ALL"]
        
        if len(overall) > 0:
            if overall["accuracy"].sum() > 0:
                metric = "accuracy"
            else:
                metric = "r2"
            
            print(f"\nOverall Performance ({metric}):")
            for _, row in overall.sort_values(metric, ascending=False).iterrows():
                time_str = f"({row['train_time_seconds']:.1f}s)"
                print(f"  {row['method']:25s}: {row[metric]:.4f} {time_str}")
            
            # Calculate deltas
            tfidf_score = overall[overall["method"] == "tfidf"][metric].values[0]
            sbert_score = overall[overall["method"] == "sbert_frozen"][metric].values[0]
            ft_score = overall[overall["method"] == "distilbert_finetuned"][metric].values[0]
            
            print(f"\nDeltas vs TF-IDF:")
            print(f"  SBERT (frozen):         {sbert_score - tfidf_score:+.4f}")
            print(f"  DistilBERT (fine-tuned): {ft_score - tfidf_score:+.4f}")
            
            print(f"\nDelta (fine-tuned vs frozen):")
            print(f"  {ft_score - sbert_score:+.4f}")
            
            tfidf_time = overall[overall["method"] == "tfidf"]["train_time_seconds"].values[0]
            sbert_time = overall[overall["method"] == "sbert_frozen"]["train_time_seconds"].values[0]
            ft_time = overall[overall["method"] == "distilbert_finetuned"]["train_time_seconds"].values[0]
            
            print(f"\nTraining Time:")
            print(f"  TF-IDF:      {tfidf_time:.1f}s (1.0x)")
            print(f"  SBERT:       {sbert_time:.1f}s ({sbert_time/tfidf_time:.1f}x)")
            print(f"  Fine-tuned:  {ft_time:.1f}s ({ft_time/tfidf_time:.1f}x)")


def main():
    parser = argparse.ArgumentParser(
        description="Compare fine-tuned vs frozen embeddings"
    )
    parser.add_argument(
        "--datasets", nargs="+",
        default=["financial_phrasebank", "bitcoin_tweets", "airbnb_nyc"],
        help="Datasets to run",
    )
    parser.add_argument(
        "--sample-size", type=int, default=1000,
        help="Sample size per dataset (fine-tuning is expensive)",
    )
    parser.add_argument(
        "--no-fog-bins", action="store_true",
        help="Skip per-fog-bin experiments",
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="Quick mode: smaller sample, no bins",
    )
    
    args = parser.parse_args()
    
    if args.quick:
        args.sample_size = 500
        args.no_fog_bins = True
    
    print("="*70)
    print("FINE-TUNING vs FROZEN EMBEDDINGS EXPERIMENT")
    print("="*70)
    print(f"\nDatasets: {args.datasets}")
    print(f"Sample size: {args.sample_size}")
    print(f"Fog bins: {'No' if args.no_fog_bins else 'Yes'}")
    print(f"Started: {datetime.now()}")
    
    all_results = []
    
    for dataset in args.datasets:
        try:
            results = run_finetuning_experiment(
                dataset,
                sample_size=args.sample_size,
                include_fog_bins=not args.no_fog_bins,
            )
            all_results.append(results)
        except Exception as e:
            print(f"Error with {dataset}: {e}")
            import traceback
            traceback.print_exc()
    
    if all_results:
        combined = pd.concat(all_results, ignore_index=True)
        
        output_path = RESULTS_DIR / "finetuning_comparison.csv"
        combined.to_csv(output_path, index=False)
        print(f"\n\nResults saved to: {output_path}")
        
        analyze_results(combined)
    
    print(f"\nCompleted: {datetime.now()}")


if __name__ == "__main__":
    main()


