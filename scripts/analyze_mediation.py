"""
TASK-4.2: RQ1 Execution - Global Mediation Analysis

Calculates the Average Causal Mediation Effect (ACME) for each domain
to answer RQ1: What semantic properties mediate embedding effectiveness?

Mediators tested:
- M1: Sentiment Intensity Divergence (Transformer Confidence vs VADER)
- M2: Entity Density
- M3: Lexical Diversity (MTLD)
"""

import sys
import argparse
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import DataLoaderFactory
from src.features.complexity_metrics import add_metrics_to_dataframe
from src.features.sentiment_metrics import (
    add_sentiment_metrics_to_dataframe,
    compute_sentiment_divergence,
)
from src.analysis.mediation import (
    calculate_mediation,
    analyze_multiple_mediators,
    compare_embedding_mediation,
    MediationResult,
)
from src.models.embedder import EMBEDDINGS_DIR

# Directories
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Mediator definitions
MEDIATORS = {
    "sentiment_divergence": {
        "description": "Difference between Transformer confidence and VADER compound",
        "hypothesis": "High divergence indicates domain-specific sentiment that Transformers capture better",
    },
    "entity_density": {
        "description": "Named entities per word",
        "hypothesis": "High entity density benefits Transformers (contextual understanding)",
    },
    "lexical_diversity_mtld": {
        "description": "Measure of Textual Lexical Diversity",
        "hypothesis": "High diversity indicates complex text where Transformers excel",
    },
    "fog_index": {
        "description": "Gunning Fog readability score",
        "hypothesis": "High complexity text benefits from Transformer's deep understanding",
    },
}


def load_dataset_with_features(
    dataset_name: str,
    compute_sentiment: bool = True,
    sample_size: Optional[int] = None,
) -> pd.DataFrame:
    """Load dataset and compute all semantic features."""
    print(f"Loading {dataset_name}...")
    loader = DataLoaderFactory.get_loader(dataset_name)
    df = loader.get_data()

    if sample_size and len(df) > sample_size:
        df = df.sample(sample_size, random_state=42)
        print(f"  Sampled to {sample_size} rows")

    # Add complexity metrics
    print("  Computing complexity metrics...")
    df = add_metrics_to_dataframe(df, text_column="text", show_progress=True)

    if compute_sentiment:
        print("  Computing sentiment metrics...")
        df = add_sentiment_metrics_to_dataframe(
            df, text_column="text", show_progress=True
        )

        if "vader_compound" in df.columns and "finbert_pos_prob" in df.columns:
            df["sentiment_divergence"] = compute_sentiment_divergence(
                df["vader_compound"].values,
                df["finbert_pos_prob"].values,
            )

    return df


def load_embeddings(dataset_name: str, embedding_type: str) -> Optional[np.ndarray]:
    """Load cached embeddings for a dataset."""
    cache_path = EMBEDDINGS_DIR / f"{dataset_name}_{embedding_type}_embeddings.npy"
    if cache_path.exists():
        return np.load(cache_path)
    print(f"  Warning: Embeddings not found: {cache_path}")
    return None


def run_mediation_analysis(
    dataset_name: str,
    df: pd.DataFrame,
    embedding_types: List[str] = ["bert-base", "tfidf"],
    bootstrap_samples: int = 1000,
) -> pd.DataFrame:
    """
    Run mediation analysis for all mediators on a dataset.

    Returns DataFrame with columns:
    [dataset, domain, embedding, mediator, path_a, path_b, path_c,
     indirect_effect, percent_mediated, sobel_z, sobel_pvalue, significant]
    """
    results = []

    # Get target variable
    Y = df["target"].values
    domain = df["domain"].iloc[0] if "domain" in df.columns else dataset_name

    # Prepare mediator DataFrame
    mediator_cols = [col for col in MEDIATORS.keys() if col in df.columns]
    if not mediator_cols:
        print(f"  No mediator columns found in {dataset_name}")
        return pd.DataFrame()

    mediators_df = df[mediator_cols].copy()
    print(f"  Mediators: {mediator_cols}")

    for emb_type in embedding_types:
        embeddings = load_embeddings(dataset_name, emb_type)
        if embeddings is None:
            continue

        print(f"\n  Analyzing {emb_type} embeddings...")

        for mediator_name in tqdm(mediator_cols, desc=f"    {emb_type}"):
            M = mediators_df[mediator_name].values

            # Skip if too many NaN
            valid_mask = ~(np.isnan(M) | np.isnan(Y))
            if valid_mask.sum() < 100:
                continue

            try:
                result = calculate_mediation(
                    X=embeddings[valid_mask],
                    M=M[valid_mask],
                    Y=Y[valid_mask],
                    mediator_name=mediator_name,
                    bootstrap_samples=bootstrap_samples,
                )

                results.append(
                    {
                        "dataset": dataset_name,
                        "domain": domain,
                        "embedding": emb_type,
                        "mediator": mediator_name,
                        "path_a": result.path_a,
                        "path_b": result.path_b,
                        "path_c": result.path_c,
                        "path_c_prime": result.path_c_prime,
                        "indirect_effect": result.indirect_effect,
                        "percent_mediated": result.percent_mediated,
                        "sobel_z": result.sobel_z,
                        "sobel_pvalue": result.sobel_pvalue,
                        "ci_lower": result.indirect_ci_lower,
                        "ci_upper": result.indirect_ci_upper,
                        "significant": result.sobel_pvalue < 0.05,
                        "n_samples": result.n_samples,
                    }
                )

            except Exception as e:
                print(f"      Error with {mediator_name}: {e}")

    return pd.DataFrame(results)


def summarize_mediation_results(results_df: pd.DataFrame) -> pd.DataFrame:
    """Create summary table of mediation effects by domain and mediator."""
    if len(results_df) == 0:
        return pd.DataFrame()

    summary = (
        results_df.groupby(["domain", "mediator"])
        .agg(
            {
                "percent_mediated": ["mean", "std"],
                "indirect_effect": "mean",
                "significant": "mean",  
                "n_samples": "sum",
            }
        )
        .round(3)
    )

    summary.columns = [
        "pct_mediated_mean",
        "pct_mediated_std",
        "indirect_effect",
        "prop_significant",
        "total_n",
    ]

    return summary.reset_index()


def run_full_analysis(
    datasets: Optional[List[str]] = None,
    embedding_types: List[str] = ["bert-base", "tfidf"],
    sample_size: Optional[int] = 1000,
    bootstrap_samples: int = 500,
    compute_sentiment: bool = True,
) -> pd.DataFrame:
    """
    Run full mediation analysis across all datasets.

    Args:
        datasets: List of dataset names (default: all)
        embedding_types: Embedding types to analyze
        sample_size: Max samples per dataset (for speed)
        bootstrap_samples: Number of bootstrap samples
        compute_sentiment: Whether to compute sentiment divergence

    Returns:
        DataFrame with all mediation results
    """
    if datasets is None:
        datasets = [
            "financial_phrasebank",
            "bitcoin_tweets",
            "airbnb_nyc",
            "ag_news",
        ]

    all_results = []

    for dataset_name in datasets:
        print(f"\n{'='*60}")
        print(f"Dataset: {dataset_name}")
        print("=" * 60)

        try:
            df = load_dataset_with_features(
                dataset_name,
                compute_sentiment=compute_sentiment,
                sample_size=sample_size,
            )

            results = run_mediation_analysis(
                dataset_name, df, embedding_types, bootstrap_samples
            )

            if len(results) > 0:
                all_results.append(results)

        except Exception as e:
            print(f"Error processing {dataset_name}: {e}")
            continue

    if not all_results:
        return pd.DataFrame()

    final_results = pd.concat(all_results, ignore_index=True)
    return final_results


def main():
    parser = argparse.ArgumentParser(description="RQ1: Mediation Analysis")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Datasets to analyze",
    )
    parser.add_argument(
        "--embeddings",
        nargs="+",
        default=["bert-base", "tfidf"],
        help="Embedding types to compare",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=1000,
        help="Max samples per dataset",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=500,
        help="Bootstrap samples for CI",
    )
    parser.add_argument(
        "--no-sentiment",
        action="store_true",
        help="Skip sentiment divergence computation",
    )
    args = parser.parse_args()

    print("RQ1: Global Mediation Analysis")
    print("=" * 60)
    print(f"Testing mediators: {list(MEDIATORS.keys())}")
    print()

    results = run_full_analysis(
        datasets=args.datasets,
        embedding_types=args.embeddings,
        sample_size=args.sample_size,
        bootstrap_samples=args.bootstrap,
        compute_sentiment=not args.no_sentiment,
    )

    if len(results) == 0:
        print("No results generated.")
        return

    # Save full results
    output_file = RESULTS_DIR / "mediation_summary.csv"
    results.to_csv(output_file, index=False)
    print(f"\nFull results saved to: {output_file}")

    print("\n" + "=" * 60)
    print("MEDIATION ANALYSIS SUMMARY")
    print("=" * 60)

    summary = summarize_mediation_results(results)
    print(summary.to_string(index=False))

    print("\n" + "=" * 60)
    print("SIGNIFICANT MEDIATORS (p < 0.05)")
    print("=" * 60)

    sig_results = results[results["significant"]]
    if len(sig_results) > 0:
        for _, row in sig_results.iterrows():
            print(
                f"  {row['domain']} / {row['embedding']}: "
                f"{row['mediator']} mediates {row['percent_mediated']:.1f}% "
                f"(z={row['sobel_z']:.2f}, p={row['sobel_pvalue']:.4f})"
            )
    else:
        print("  No significant mediation effects found.")

    # Save summary
    summary_file = RESULTS_DIR / "mediation_by_domain.csv"
    summary.to_csv(summary_file, index=False)
    print(f"\nSummary saved to: {summary_file}")


if __name__ == "__main__":
    main()


