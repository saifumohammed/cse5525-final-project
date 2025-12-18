"""
Dataset Download Script for Semantic Mediators Research Project

This script downloads all required datasets from Hugging Face for the
cross-domain analysis of embedding effectiveness and semantic complexity thresholds.

Datasets:
    A. Finance (Sentiment & Volatility)
        - Financial PhraseBank: Gold standard for financial sentiment
        - Twitter Financial Sentiment: Short-form financial news sentiment

    B. Cryptocurrency (Slang & Noise)
        - Bitcoin Tweets: High noise, slang-heavy sentiment data

    C. Real Estate (Descriptive Richness)
        - Airbnb Listings: Property descriptions for lexical diversity analysis

    D. General Baselines (Control Group)
        - AG News: Topic classification baseline
        - IMDB: Sentiment classification baseline
"""

import os
from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm


DATA_DIR = Path(__file__).parent / "data"


DATASETS = {
    # A. Finance (Sentiment & Volatility)
    "finance": {
        "financial_phrasebank": {
            "hf_path": "nickmuchi/financial-classification",
            "config": None,
            "description": "Financial sentiment (combines PhraseBank + Kaggle financial text)",
            "purpose": "Test if FinBERT beats TF-IDF on short sentences",
        },
        "twitter_financial_sentiment": {
            "hf_path": "zeroshot/twitter-financial-news-sentiment",
            "config": None,
            "description": "Twitter financial news sentiment (11,932 tweets)",
            "purpose": "Short-form financial sentiment analysis",
        },
    },
    # B. Cryptocurrency (Slang & Noise)
    "crypto": {
        "bitcoin_tweets": {
            "hf_path": "ckandemir/bitcoin_tweets_sentiment_kaggle",
            "config": None,
            "description": "Bitcoin-related tweets with sentiment labels",
            "purpose": "Test Entity Density and Sentiment Intensity mediators",
        },
    },
    # C. Real Estate (Descriptive Richness)
    "real_estate": {
        "airbnb_nyc": {
            "hf_path": "gradio/NYC-Airbnb-Open-Data",
            "config": None,
            "description": "NYC Airbnb listings with descriptions and prices",
            "purpose": "Correlate Lexical Diversity against Price",
        },
        "airbnb_summaries": {
            "hf_path": "james-burton/airbnb_summaries",
            "config": None,
            "description": "Airbnb listing summaries with text descriptions",
            "purpose": "Extended real estate text analysis",
        },
    },
    # D. General Baselines (Control Group)
    "baselines": {
        "ag_news": {
            "hf_path": "fancyzhx/ag_news",
            "config": None,
            "description": "AG News topic classification (4 categories)",
            "purpose": "Baseline where simple models perform well",
        },
        "imdb": {
            "hf_path": "stanfordnlp/imdb",
            "config": None,
            "description": "IMDB movie reviews for binary sentiment",
            "purpose": "Baseline to prove the Threshold theory",
        },
    },
}


def download_dataset(name: str, config: dict, output_dir: Path) -> bool:
    """
    Download a single dataset from Hugging Face.

    Args:
        name: Dataset identifier
        config: Dataset configuration dict with hf_path and optional config
        output_dir: Directory to save the dataset

    Returns:
        True if successful, False otherwise
    """
    hf_path = config["hf_path"]
    hf_config = config.get("config")

    print(f"\n{'='*60}")
    print(f"Downloading: {name}")
    print(f"Source: {hf_path}")
    print(f"Purpose: {config['purpose']}")
    print(f"{'='*60}")

    try:
        if hf_config:
            dataset = load_dataset(hf_path, hf_config)
        else:
            dataset = load_dataset(hf_path)

        save_path = output_dir / name
        save_path.mkdir(parents=True, exist_ok=True)

        dataset.save_to_disk(str(save_path))

        print(f"Saved to: {save_path}")
        print(f"Dataset structure: {dataset}")

        return True

    except Exception as e:
        print(f"Error downloading {name}: {e}")
        return False


def download_all_datasets():
    """Download all datasets organized by domain."""

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    results = {"success": [], "failed": []}

    for domain, datasets in DATASETS.items():
        domain_dir = DATA_DIR / domain
        domain_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'#'*60}")
        print(f"DOMAIN: {domain.upper()}")
        print(f"{'#'*60}")

        for name, config in datasets.items():
            success = download_dataset(name, config, domain_dir)
            if success:
                results["success"].append(f"{domain}/{name}")
            else:
                results["failed"].append(f"{domain}/{name}")

    print("\n" + "=" * 60)
    print("DOWNLOAD SUMMARY")
    print("=" * 60)
    print(f"\nSuccessfully downloaded ({len(results['success'])}):")
    for ds in results["success"]:
        print(f"  - {ds}")

    if results["failed"]:
        print(f"\nFailed downloads ({len(results['failed'])}):")
        for ds in results["failed"]:
            print(f"  - {ds}")

    return results


def list_available_datasets():
    """Print available datasets and their purposes."""
    print("\nAvailable Datasets for Download:")
    print("=" * 60)

    for domain, datasets in DATASETS.items():
        print(f"\n{domain.upper()}:")
        for name, config in datasets.items():
            print(f"  - {name}")
            print(f"    Source: {config['hf_path']}")
            print(f"    Purpose: {config['purpose']}")


def download_single_dataset(domain: str, name: str):
    """Download a single specified dataset."""
    if domain not in DATASETS:
        print(f"Unknown domain: {domain}")
        print(f"Available domains: {list(DATASETS.keys())}")
        return False

    if name not in DATASETS[domain]:
        print(f"Unknown dataset: {name}")
        print(f"Available datasets in {domain}: {list(DATASETS[domain].keys())}")
        return False

    domain_dir = DATA_DIR / domain
    domain_dir.mkdir(parents=True, exist_ok=True)

    config = DATASETS[domain][name]
    return download_dataset(name, config, domain_dir)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Download datasets for Semantic Mediators research"
    )
    parser.add_argument("--list", action="store_true", help="List available datasets")
    parser.add_argument(
        "--domain",
        type=str,
        choices=["finance", "crypto", "real_estate", "baselines"],
        help="Download datasets from a specific domain only",
    )
    parser.add_argument(
        "--dataset", type=str, help="Download a specific dataset (requires --domain)"
    )
    parser.add_argument("--all", action="store_true", help="Download all datasets")

    args = parser.parse_args()

    if args.list:
        list_available_datasets()
    elif args.dataset and args.domain:
        download_single_dataset(args.domain, args.dataset)
    elif args.domain:
        domain_dir = DATA_DIR / args.domain
        domain_dir.mkdir(parents=True, exist_ok=True)

        print(f"Downloading all datasets from domain: {args.domain}")
        for name, config in DATASETS[args.domain].items():
            download_dataset(name, config, domain_dir)
    elif args.all:
        download_all_datasets()
    else:
        parser.print_help()
        print("\nExample usage:")
        print("  python download_datasets.py --list")
        print("  python download_datasets.py --all")
        print("  python download_datasets.py --domain finance")
        print(
            "  python download_datasets.py --domain finance --dataset financial_phrasebank"
        )
