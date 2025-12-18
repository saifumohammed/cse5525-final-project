"""
TASK-2.2: Semantic Mediator - Entity & Lexical Metrics

Extract "Classical" semantic mediators from raw text:
- Lexical Diversity (TTR, MTLD)
- Entity Density (NER-based)
- Syntactic Complexity (Fog Index) - Added per doc.md Section 2.3
- Text Length
"""

import re
from typing import Dict, List, Optional, Union
from collections import Counter
import numpy as np

# Lazy imports for optional dependencies
_spacy_model = None
_nlp = None


def _get_spacy_nlp():
    """Lazy load spaCy model."""
    global _nlp
    if _nlp is None:
        import spacy
        try:
            _nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("Downloading spaCy model...")
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
            _nlp = spacy.load("en_core_web_sm")
    return _nlp


def tokenize_simple(text: str) -> List[str]:
    """Simple word tokenization without external dependencies."""
    text = text.lower()
    tokens = re.findall(r'\b[a-z]+\b', text)
    return tokens


def calculate_ttr(tokens: List[str]) -> float:
    """
    Calculate Type-Token Ratio (TTR).
    TTR = (Number of unique words) / (Total words)
    
    Note: TTR is sensitive to text length - longer texts tend to have lower TTR.
    """
    if not tokens:
        return 0.0
    return len(set(tokens)) / len(tokens)


def calculate_mtld(tokens: List[str], threshold: float = 0.72) -> float:
    """
    Calculate Measure of Textual Lexical Diversity (MTLD).
    
    MTLD is more stable across text lengths than TTR.
    It measures the average length of sequential word strings 
    that maintain a TTR above a threshold.
    
    Args:
        tokens: List of word tokens
        threshold: TTR threshold (default 0.72 per McCarthy & Jarvis 2010)
    """
    if len(tokens) < 10:
        return 0.0

    def _mtld_forward(tokens: List[str], threshold: float) -> float:
        factors = 0
        factor_count = 0
        types = set()

        for token in tokens:
            types.add(token)
            factor_count += 1
            ttr = len(types) / factor_count

            if ttr <= threshold:
                factors += 1
                types = set()
                factor_count = 0

        # Handle remainder
        if factor_count > 0:
            ttr = len(types) / factor_count
            factors += (1 - ttr) / (1 - threshold)

        return len(tokens) / factors if factors > 0 else len(tokens)

    # Calculate MTLD in both directions and average
    forward = _mtld_forward(tokens, threshold)
    backward = _mtld_forward(tokens[::-1], threshold)

    return (forward + backward) / 2


def calculate_entity_density(text: str) -> Dict[str, float]:
    """
    Calculate entity density using spaCy NER.
    
    Entity Density = (Count of Named Entities) / (Total Word Count)
    
    Returns:
        Dictionary with entity_density and entity_counts by type
    """
    nlp = _get_spacy_nlp()
    doc = nlp(text)

    total_words = len([token for token in doc if token.is_alpha])
    entities = list(doc.ents)

    if total_words == 0:
        return {
            "entity_density": 0.0,
            "entity_count": 0,
            "entity_types": {}
        }

    # Count entities by type
    entity_types = Counter(ent.label_ for ent in entities)

    return {
        "entity_density": len(entities) / total_words,
        "entity_count": len(entities),
        "entity_types": dict(entity_types)
    }


def count_syllables(word: str) -> int:
    """
    Estimate syllable count for a word.
    Uses a simple heuristic based on vowel groups.
    """
    word = word.lower()
    vowels = "aeiouy"
    count = 0
    prev_vowel = False

    for char in word:
        is_vowel = char in vowels
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel

    # Handle silent e
    if word.endswith("e") and count > 1:
        count -= 1

    return max(1, count)


def calculate_fog_index(text: str) -> float:
    """
    Calculate Gunning Fog Index (Syntactic Complexity).
    
    Fog Index = 0.4 * (Average Sentence Length + Percentage of Complex Words)
    
    Complex words: words with 3+ syllables (excluding proper nouns, 
    compound words, and common suffixes like -es, -ed, -ing)
    
    From doc.md Section 2.3: High syntactic complexity may indicate
    "management obfuscation" in financial texts.
    """
    # Split into sentences
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]

    if not sentences:
        return 0.0

    # Tokenize
    words = tokenize_simple(text)
    if not words:
        return 0.0

    # Calculate average sentence length
    avg_sentence_length = len(words) / len(sentences)

    # Count complex words (3+ syllables)
    complex_words = 0
    for word in words:
        if len(word) >= 3:  # Skip very short words
            syllables = count_syllables(word)
            if syllables >= 3:
                complex_words += 1

    complex_word_percentage = (complex_words / len(words)) * 100

    # Fog Index formula
    fog_index = 0.4 * (avg_sentence_length + complex_word_percentage)

    return fog_index


def calculate_text_length(text: str) -> Dict[str, int]:
    """
    Calculate various text length metrics.
    
    Returns:
        Dictionary with character count, word count, and sentence count
    """
    words = tokenize_simple(text)
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]

    return {
        "char_count": len(text),
        "word_count": len(words),
        "sentence_count": len(sentences),
        "avg_word_length": np.mean([len(w) for w in words]) if words else 0
    }


def extract_complexity_metrics(text: str, include_entities: bool = True) -> Dict[str, float]:
    """
    Extract all complexity metrics for a given text.
    
    Args:
        text: Raw text string
        include_entities: Whether to compute entity density (slower)
        
    Returns:
        Dictionary with all metrics
    """
    if not text or not isinstance(text, str):
        return {
            "ttr": 0.0,
            "mtld": 0.0,
            "fog_index": 0.0,
            "word_count": 0,
            "sentence_count": 0,
            "char_count": 0,
            "avg_word_length": 0.0,
            "entity_density": 0.0,
            "entity_count": 0
        }

    tokens = tokenize_simple(text)
    length_metrics = calculate_text_length(text)

    metrics = {
        "ttr": calculate_ttr(tokens),
        "mtld": calculate_mtld(tokens),
        "fog_index": calculate_fog_index(text),
        **length_metrics
    }

    if include_entities:
        entity_metrics = calculate_entity_density(text)
        metrics["entity_density"] = entity_metrics["entity_density"]
        metrics["entity_count"] = entity_metrics["entity_count"]
    else:
        metrics["entity_density"] = 0.0
        metrics["entity_count"] = 0

    return metrics


def extract_metrics_batch(
    texts: List[str],
    include_entities: bool = True,
    n_jobs: int = -1,
    show_progress: bool = True
) -> List[Dict[str, float]]:
    """
    Extract complexity metrics for a batch of texts.
    
    Uses parallel processing for efficiency on large datasets.
    
    Args:
        texts: List of text strings
        include_entities: Whether to compute entity density
        n_jobs: Number of parallel jobs (-1 for all cores)
        show_progress: Show progress bar
        
    Returns:
        List of metric dictionaries
    """
    try:
        from tqdm import tqdm
        iterator = tqdm(texts, desc="Extracting metrics") if show_progress else texts
    except ImportError:
        iterator = texts

    # For now, simple sequential processing
    # TODO: Add parallel processing with pandarallel or joblib
    results = []
    for text in iterator:
        metrics = extract_complexity_metrics(text, include_entities=include_entities)
        results.append(metrics)

    return results


def add_metrics_to_dataframe(
    df,
    text_column: str = "text",
    include_entities: bool = True,
    show_progress: bool = True
):
    """
    Add complexity metrics as new columns to a DataFrame.
    
    Args:
        df: pandas DataFrame
        text_column: Name of the text column
        include_entities: Whether to compute entity density
        show_progress: Show progress bar
        
    Returns:
        DataFrame with added metric columns
    """
    import pandas as pd

    texts = df[text_column].tolist()
    metrics_list = extract_metrics_batch(
        texts,
        include_entities=include_entities,
        show_progress=show_progress
    )

    metrics_df = pd.DataFrame(metrics_list)
    
    return pd.concat([df.reset_index(drop=True), metrics_df], axis=1)


if __name__ == "__main__":
    # Test the metrics
    test_texts = [
        "Apple Inc. announced record profits today in Cupertino.",
        "Bitcoin to the moon! HODL gang rise up! LFG!!!",
        "This cozy apartment in Manhattan offers stunning views of Central Park.",
        "The implementation of sophisticated derivative instruments necessitates comprehensive risk assessment.",
    ]

    print("Testing Complexity Metrics:")
    print("=" * 60)

    for text in test_texts:
        print(f"\nText: {text[:60]}...")
        metrics = extract_complexity_metrics(text)
        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")



