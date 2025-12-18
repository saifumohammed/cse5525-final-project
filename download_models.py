"""
Model Download Script for Semantic Mediators Research Project

Downloads all required models from Hugging Face for comparing embedding methods
across different semantic complexity thresholds.

Models:
    A. Transformer Models (Contextual Embeddings)
        - BERT: Base transformer for general text
        - DistilBERT: Compressed transformer for efficiency comparison
        - FinBERT: Domain-specific for financial sentiment
        - CryptoBERT: Domain-specific for cryptocurrency text

    B. Static Embeddings
        - Word2Vec: Google News pretrained vectors
        - GloVe: Stanford pretrained vectors

    C. Sentiment Analysis
        - FinBERT-Sentiment: Financial sentiment classification
        - VADER: Lexicon-based sentiment (via nltk)

    D. NER Models
        - spaCy: Named entity recognition for entity density
"""

import os
from pathlib import Path
from typing import Optional

# Hugging Face models to download
TRANSFORMER_MODELS = {
    # Base models for embeddings
    "bert-base": {
        "hf_id": "bert-base-uncased",
        "description": "Base BERT model for general text embeddings",
        "purpose": "Transformer baseline for semantic complexity threshold tests",
    },
    "distilbert-base": {
        "hf_id": "distilbert-base-uncased",
        "description": "Distilled BERT - 40% smaller, 60% faster",
        "purpose": "Efficiency comparison (Table 1 in paper)",
    },
    # Domain-specific models
    "finbert": {
        "hf_id": "ProsusAI/finbert",
        "description": "BERT fine-tuned on financial text",
        "purpose": "Financial sentiment and embedding analysis",
    },
    "finbert-sentiment": {
        "hf_id": "yiyanghkust/finbert-tone",
        "description": "FinBERT for sentiment classification (positive/negative/neutral)",
        "purpose": "Financial sentiment intensity measurement",
    },
    "cryptobert": {
        "hf_id": "ElKulako/cryptobert",
        "description": "BERT fine-tuned on cryptocurrency text",
        "purpose": "Crypto slang and sentiment analysis (Section 4.1)",
    },
}

# Static embedding models
STATIC_EMBEDDINGS = {
    "word2vec": {
        "source": "gensim-data",
        "model_name": "word2vec-google-news-300",
        "description": "Google News Word2Vec (3M words, 300 dimensions)",
        "purpose": "Static embedding baseline comparison",
    },
    "glove": {
        "source": "gensim-data",
        "model_name": "glove-wiki-gigaword-300",
        "description": "GloVe trained on Wikipedia + Gigaword (400K words, 300 dims)",
        "purpose": "Alternative static embedding baseline",
    },
}

# Sentence transformers for efficient embeddings
SENTENCE_TRANSFORMERS = {
    "all-mpnet-base": {
        "hf_id": "sentence-transformers/all-mpnet-base-v2",
        "description": "Best quality sentence embeddings",
        "purpose": "High-quality document embeddings",
    },
    "all-MiniLM": {
        "hf_id": "sentence-transformers/all-MiniLM-L6-v2",
        "description": "Fast sentence embeddings (5x faster than mpnet)",
        "purpose": "Efficient embedding generation",
    },
}

MODELS_DIR = Path(__file__).parent / "models"


def download_transformers():
    """Download Hugging Face transformer models."""
    from transformers import (
        AutoModel,
        AutoTokenizer,
        AutoModelForSequenceClassification,
    )

    print("\n" + "=" * 60)
    print("DOWNLOADING TRANSFORMER MODELS")
    print("=" * 60)

    save_dir = MODELS_DIR / "transformers"
    save_dir.mkdir(parents=True, exist_ok=True)

    for name, config in TRANSFORMER_MODELS.items():
        model_path = save_dir / name
        hf_id = config["hf_id"]

        print(f"\n[{name}] {config['description']}")
        print(f"  Source: {hf_id}")
        print(f"  Purpose: {config['purpose']}")

        try:
            # Download tokenizer
            print(f"  Downloading tokenizer...")
            tokenizer = AutoTokenizer.from_pretrained(hf_id)
            tokenizer.save_pretrained(str(model_path))

            # Download model (use classification model for sentiment models)
            print(f"  Downloading model...")
            if "sentiment" in name or "tone" in hf_id:
                model = AutoModelForSequenceClassification.from_pretrained(hf_id)
            else:
                model = AutoModel.from_pretrained(hf_id)
            model.save_pretrained(str(model_path))

            print(f"  Saved to: {model_path}")

        except Exception as e:
            print(f"  Error: {e}")


def download_sentence_transformers():
    """Download sentence transformer models for efficient embeddings."""
    from sentence_transformers import SentenceTransformer

    print("\n" + "=" * 60)
    print("DOWNLOADING SENTENCE TRANSFORMERS")
    print("=" * 60)

    save_dir = MODELS_DIR / "sentence_transformers"
    save_dir.mkdir(parents=True, exist_ok=True)

    for name, config in SENTENCE_TRANSFORMERS.items():
        model_path = save_dir / name
        hf_id = config["hf_id"]

        print(f"\n[{name}] {config['description']}")
        print(f"  Source: {hf_id}")
        print(f"  Purpose: {config['purpose']}")

        try:
            print(f"  Downloading...")
            model = SentenceTransformer(hf_id)
            model.save(str(model_path))
            print(f"  Saved to: {model_path}")

        except Exception as e:
            print(f"  Error: {e}")


def download_static_embeddings():
    """Download Word2Vec and GloVe pretrained vectors."""
    import gensim.downloader as api

    print("\n" + "=" * 60)
    print("DOWNLOADING STATIC EMBEDDINGS")
    print("=" * 60)

    save_dir = MODELS_DIR / "static_embeddings"
    save_dir.mkdir(parents=True, exist_ok=True)

    for name, config in STATIC_EMBEDDINGS.items():
        model_name = config["model_name"]

        print(f"\n[{name}] {config['description']}")
        print(f"  Source: gensim-data/{model_name}")
        print(f"  Purpose: {config['purpose']}")

        try:
            print(f"  Downloading (this may take a while)...")
            model = api.load(model_name)

            # Save the model
            model_path = save_dir / f"{name}.kv"
            model.save(str(model_path))
            print(f"  Saved to: {model_path}")

        except Exception as e:
            print(f"  Error: {e}")


def download_spacy_model():
    """Download spaCy model for NER (entity density calculation)."""
    import subprocess

    print("\n" + "=" * 60)
    print("DOWNLOADING SPACY NER MODEL")
    print("=" * 60)

    print("\n[spacy-en] English NER model")
    print("  Purpose: Named entity recognition for entity density metric")

    try:
        subprocess.run(
            ["python", "-m", "spacy", "download", "en_core_web_sm"],
            check=True,
        )
        print("  Downloaded: en_core_web_sm")
    except Exception as e:
        print(f"  Error: {e}")


def download_nltk_data():
    """Download NLTK data for VADER sentiment and text processing."""
    import nltk

    print("\n" + "=" * 60)
    print("DOWNLOADING NLTK DATA")
    print("=" * 60)

    nltk_packages = [
        ("vader_lexicon", "VADER sentiment lexicon"),
        ("punkt", "Sentence tokenizer"),
        ("punkt_tab", "Sentence tokenizer data"),
        ("stopwords", "Stop words for text cleaning"),
        ("averaged_perceptron_tagger", "POS tagger"),
    ]

    for package, description in nltk_packages:
        print(f"\n[{package}] {description}")
        try:
            nltk.download(package, quiet=True)
            print(f"  Downloaded successfully")
        except Exception as e:
            print(f"  Error: {e}")


def list_available_models():
    """Print all available models."""
    print("\n" + "=" * 60)
    print("AVAILABLE MODELS FOR DOWNLOAD")
    print("=" * 60)

    print("\nTRANSFORMER MODELS:")
    for name, config in TRANSFORMER_MODELS.items():
        print(f"  - {name}: {config['hf_id']}")
        print(f"    {config['purpose']}")

    print("\nSENTENCE TRANSFORMERS:")
    for name, config in SENTENCE_TRANSFORMERS.items():
        print(f"  - {name}: {config['hf_id']}")
        print(f"    {config['purpose']}")

    print("\nSTATIC EMBEDDINGS:")
    for name, config in STATIC_EMBEDDINGS.items():
        print(f"  - {name}: {config['model_name']}")
        print(f"    {config['purpose']}")

    print("\nNLP TOOLS:")
    print("  - spacy: en_core_web_sm (NER for entity density)")
    print("  - nltk: vader_lexicon, punkt, stopwords (sentiment & tokenization)")


def download_all():
    """Download all models."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Download in order of importance
    download_transformers()
    download_sentence_transformers()
    download_nltk_data()
    download_spacy_model()
    download_static_embeddings()  # Last because these are large

    print("\n" + "=" * 60)
    print("DOWNLOAD COMPLETE")
    print("=" * 60)
    print(f"\nAll models saved to: {MODELS_DIR}")


def download_minimal():
    """Download only essential models for quick start."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("MINIMAL DOWNLOAD (Essential models only)")
    print("=" * 60)

    # Only download the most important models
    from transformers import (
        AutoModel,
        AutoTokenizer,
        AutoModelForSequenceClassification,
    )

    essential = ["bert-base", "distilbert-base", "finbert-sentiment"]
    save_dir = MODELS_DIR / "transformers"
    save_dir.mkdir(parents=True, exist_ok=True)

    for name in essential:
        config = TRANSFORMER_MODELS[name]
        model_path = save_dir / name
        hf_id = config["hf_id"]

        print(f"\n[{name}] {config['description']}")

        try:
            tokenizer = AutoTokenizer.from_pretrained(hf_id)
            tokenizer.save_pretrained(str(model_path))

            if "sentiment" in name:
                model = AutoModelForSequenceClassification.from_pretrained(hf_id)
            else:
                model = AutoModel.from_pretrained(hf_id)
            model.save_pretrained(str(model_path))

            print(f"  Saved to: {model_path}")
        except Exception as e:
            print(f"  Error: {e}")

    # Download NLTK essentials
    download_nltk_data()

    print("\n" + "=" * 60)
    print("MINIMAL DOWNLOAD COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Download models for Semantic Mediators research"
    )
    parser.add_argument("--list", action="store_true", help="List available models")
    parser.add_argument("--all", action="store_true", help="Download all models")
    parser.add_argument(
        "--minimal", action="store_true", help="Download essential models only"
    )
    parser.add_argument(
        "--transformers", action="store_true", help="Download transformer models only"
    )
    parser.add_argument(
        "--sentence-transformers",
        action="store_true",
        help="Download sentence transformers only",
    )
    parser.add_argument(
        "--static", action="store_true", help="Download static embeddings only"
    )
    parser.add_argument("--nltk", action="store_true", help="Download NLTK data only")
    parser.add_argument(
        "--spacy", action="store_true", help="Download spaCy model only"
    )

    args = parser.parse_args()

    if args.list:
        list_available_models()
    elif args.all:
        download_all()
    elif args.minimal:
        download_minimal()
    elif args.transformers:
        download_transformers()
    elif args.sentence_transformers:
        download_sentence_transformers()
    elif args.static:
        download_static_embeddings()
    elif args.nltk:
        download_nltk_data()
    elif args.spacy:
        download_spacy_model()
    else:
        parser.print_help()
        print("\nExample usage:")
        print("  python download_models.py --list")
        print("  python download_models.py --minimal  # Quick start")
        print("  python download_models.py --all      # Full download")
        print("  python download_models.py --transformers")
