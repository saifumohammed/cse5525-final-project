"""
TASK-4.5: Robustness Check - Temporal Drift Analysis

Specifically for the Crypto dataset:
1. Calculate Temporal Semantic Volatility (TSV): cosine distance between
   average embeddings of consecutive weeks
2. Correlate TSV with model performance degradation
3. Test hypothesis: High TSV degrades Transformer performance more/less than TF-IDF

This checks robustness of our findings under distribution shift.
"""

import sys
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from scipy.spatial.distance import cosine
from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import DataLoaderFactory
from src.models.embedder import EMBEDDINGS_DIR

# Directories
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def load_crypto_data_with_timestamps() -> pd.DataFrame:
    """Load Bitcoin tweets dataset with timestamps."""
    loader = DataLoaderFactory.get_loader("bitcoin_tweets")
    df = loader.get_data()
    

    if "timestamp" not in df.columns:
        raise ValueError("Crypto dataset missing timestamp column")
    

    if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    

    df = df.sort_values("timestamp").reset_index(drop=True)
    
    return df


def load_embeddings(embedding_type: str) -> Optional[np.ndarray]:
    """Load cached embeddings for Bitcoin tweets."""
    cache_path = EMBEDDINGS_DIR / f"bitcoin_tweets_{embedding_type}_embeddings.npy"
    if cache_path.exists():
        return np.load(cache_path)
    return None


def compute_weekly_embeddings(
    df: pd.DataFrame,
    embeddings: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Compute average embedding for each week.
    
    Args:
        df: DataFrame with timestamp column
        embeddings: Embedding matrix aligned with df
        
    Returns:
        Dict mapping week string to average embedding
    """

    df = df.copy()
    df["week"] = df["timestamp"].dt.to_period("W").astype(str)
    
    weekly_embeddings = {}
    
    for week, group in df.groupby("week"):
        indices = group.index.tolist()
        if len(indices) >= 10:  
            weekly_embeddings[week] = embeddings[indices].mean(axis=0)
    
    return weekly_embeddings


def compute_tsv(weekly_embeddings: Dict[str, np.ndarray]) -> pd.DataFrame:
    """
    Compute Temporal Semantic Volatility (TSV).
    
    TSV = cosine distance between consecutive weekly embeddings.
    High TSV indicates rapid narrative/semantic shift.
    
    Args:
        weekly_embeddings: Dict mapping week to average embedding
        
    Returns:
        DataFrame with week and TSV columns
    """
    weeks = sorted(weekly_embeddings.keys())
    
    results = []
    
    for i in range(len(weeks) - 1):
        week_t = weeks[i]
        week_t1 = weeks[i + 1]
        
        emb_t = weekly_embeddings[week_t]
        emb_t1 = weekly_embeddings[week_t1]
        
        tsv = cosine(emb_t, emb_t1)
        
        results.append({
            "week": week_t1,
            "week_prev": week_t,
            "tsv": tsv,
        })
    
    return pd.DataFrame(results)


def compute_weekly_performance(
    df: pd.DataFrame,
    embeddings: np.ndarray,
) -> pd.DataFrame:
    """
    Compute model performance for each week using leave-one-week-out.
    
    For each week:
    - Train on all other weeks
    - Test on current week
    - Record accuracy
    
    Args:
        df: DataFrame with timestamp and target columns
        embeddings: Embedding matrix
        
    Returns:
        DataFrame with week and performance columns
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score
    
    df = df.copy()
    df["week"] = df["timestamp"].dt.to_period("W").astype(str)
    
    weeks = df["week"].unique()
    weeks = sorted(weeks)
    
    scaler = StandardScaler()
    
    results = []
    
    for test_week in tqdm(weeks, desc="Computing weekly performance"):
        train_mask = df["week"] != test_week
        test_mask = df["week"] == test_week
        
        if train_mask.sum() < 50 or test_mask.sum() < 10:
            continue
        
        X_train = embeddings[train_mask]
        X_test = embeddings[test_mask]
        Y_train = df.loc[train_mask, "target"].values
        Y_test = df.loc[test_mask, "target"].values
        
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        model = LogisticRegression(max_iter=1000, random_state=42)
        model.fit(X_train_scaled, Y_train)
        Y_pred = model.predict(X_test_scaled)
        
        accuracy = accuracy_score(Y_test, Y_pred)
        error_rate = 1 - accuracy
        
        results.append({
            "week": test_week,
            "accuracy": accuracy,
            "error_rate": error_rate,
            "n_samples": test_mask.sum(),
        })
    
    return pd.DataFrame(results)


def analyze_drift_correlation(
    tsv_df: pd.DataFrame,
    perf_df: pd.DataFrame,
) -> Dict:
    """
    Analyze correlation between TSV and model performance.
    
    Args:
        tsv_df: DataFrame with week and TSV
        perf_df: DataFrame with week and error_rate
        
    Returns:
        Dictionary with correlation statistics
    """
    merged = pd.merge(tsv_df, perf_df, on="week", how="inner")
    
    if len(merged) < 5:
        return {"error": "Insufficient data for correlation"}
    
    # Compute correlations
    pearson_r, pearson_p = pearsonr(merged["tsv"], merged["error_rate"])
    spearman_r, spearman_p = spearmanr(merged["tsv"], merged["error_rate"])
    
    return {
        "n_weeks": len(merged),
        "tsv_mean": merged["tsv"].mean(),
        "tsv_std": merged["tsv"].std(),
        "error_rate_mean": merged["error_rate"].mean(),
        "error_rate_std": merged["error_rate"].std(),
        "pearson_r": pearson_r,
        "pearson_p": pearson_p,
        "spearman_r": spearman_r,
        "spearman_p": spearman_p,
        "correlation_significant": pearson_p < 0.05 or spearman_p < 0.05,
    }


def run_full_drift_analysis(
    embedding_types: List[str] = ["tfidf", "bert-base"],
) -> pd.DataFrame:
    """
    Run full temporal drift analysis comparing embedding types.
    
    Tests hypothesis: High TSV degrades Transformer performance
    more than Classical methods (or vice versa).
    
    Args:
        embedding_types: List of embedding types to compare
        
    Returns:
        DataFrame with correlation results for each embedding type
    """
    print("Loading Crypto dataset...")
    df = load_crypto_data_with_timestamps()
    print(f"Loaded {len(df)} samples")
    print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    
    all_results = []
    
    for emb_type in embedding_types:
        print(f"\n{'='*50}")
        print(f"Analyzing {emb_type}")
        print("="*50)
        
        embeddings = load_embeddings(emb_type)
        if embeddings is None:
            print(f"Embeddings not found for {emb_type}")
            continue
        
  
        if len(embeddings) != len(df):
            print(f"Embedding size mismatch: {len(embeddings)} vs {len(df)}")
            continue
        
 
        print("Computing weekly embeddings...")
        weekly_emb = compute_weekly_embeddings(df, embeddings)
        print(f"Found {len(weekly_emb)} weeks with sufficient data")
        
        print("Computing Temporal Semantic Volatility...")
        tsv_df = compute_tsv(weekly_emb)
        print(f"TSV mean: {tsv_df['tsv'].mean():.4f}, std: {tsv_df['tsv'].std():.4f}")
        
        print("Computing weekly performance...")
        perf_df = compute_weekly_performance(df, embeddings)
        
        print("Analyzing TSV-Performance correlation...")
        corr_results = analyze_drift_correlation(tsv_df, perf_df)
        corr_results["embedding_type"] = emb_type
        
        all_results.append(corr_results)
        
        print(f"\nResults for {emb_type}:")
        print(f"  Pearson r: {corr_results.get('pearson_r', 0):.4f} (p={corr_results.get('pearson_p', 1):.4f})")
        print(f"  Spearman r: {corr_results.get('spearman_r', 0):.4f} (p={corr_results.get('spearman_p', 1):.4f})")
        
        if corr_results.get("correlation_significant"):
            direction = "increases" if corr_results["pearson_r"] > 0 else "decreases"
            print(f"  SIGNIFICANT: High TSV {direction} error rate for {emb_type}")
    
    return pd.DataFrame(all_results)


def print_correlation_matrix(results_df: pd.DataFrame):
    """Print formatted correlation matrix."""
    print("\n" + "="*60)
    print("TEMPORAL DRIFT CORRELATION MATRIX")
    print("="*60)
    print("\nCorrelation between TSV (Semantic Volatility) and Error Rate:")
    print("-"*60)
    
    for _, row in results_df.iterrows():
        emb_type = row["embedding_type"]
        pearson_r = row.get("pearson_r", 0)
        pearson_p = row.get("pearson_p", 1)
        sig = "*" if pearson_p < 0.05 else ""
        
        print(f"  {emb_type:20s}: r = {pearson_r:+.4f}{sig} (p = {pearson_p:.4f})")
    
    print("-"*60)
    print("* indicates statistical significance (p < 0.05)")
    
    # Interpretation
    print("\nInterpretation:")
    if len(results_df) >= 2:
        tfidf_r = results_df[results_df["embedding_type"].str.contains("tfidf", case=False)]["pearson_r"].values
        bert_r = results_df[results_df["embedding_type"].str.contains("bert", case=False)]["pearson_r"].values
        
        if len(tfidf_r) > 0 and len(bert_r) > 0:
            if bert_r[0] > tfidf_r[0]:
                print("  - Transformers are MORE sensitive to temporal drift")
                print("  - In volatile markets, consider using Classical methods")
            else:
                print("  - Transformers are MORE robust to temporal drift")
                print("  - Transformers maintain performance despite narrative shifts")


def main():
    parser = argparse.ArgumentParser(description="Temporal Drift Robustness Check")
    parser.add_argument(
        "--embeddings", nargs="+", default=["tfidf", "bert-base"],
        help="Embedding types to compare",
    )
    args = parser.parse_args()
    
    print("TASK-4.5: Temporal Drift Analysis")
    print("="*60)
    print("Hypothesis: High Temporal Semantic Volatility (TSV)")
    print("degrades model performance differently for Classical vs Transformer")
    print()
    
    results = run_full_drift_analysis(embedding_types=args.embeddings)
    
    if len(results) == 0:
        print("\nNo results generated. Ensure embeddings are cached.")
        return
    
    # Save results
    output_file = RESULTS_DIR / "temporal_drift_analysis.csv"
    results.to_csv(output_file, index=False)
    print(f"\nResults saved to: {output_file}")
    
    # Correlation 
    print_correlation_matrix(results)


if __name__ == "__main__":
    main()



