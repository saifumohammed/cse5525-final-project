"""
TASK-2.3: Semantic Mediator - Sentiment Intensity (Hybrid)

Compare "surface" sentiment (lexicon-based) vs "deep" sentiment (transformer-based).
- Classical: VADER compound score
- Transformer: FinBERT softmax probability (confidence as intensity proxy)
- Divergence: Absolute difference between VADER and FinBERT scores
"""

from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
import numpy as np

# Lazy imports
_vader_analyzer = None
_finbert_model = None
_finbert_tokenizer = None
_device = None


def _get_vader():
    """Lazy load VADER sentiment analyzer."""
    global _vader_analyzer
    if _vader_analyzer is None:
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            _vader_analyzer = SentimentIntensityAnalyzer()
        except ImportError:
            import nltk
            nltk.download('vader_lexicon', quiet=True)
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            _vader_analyzer = SentimentIntensityAnalyzer()
    return _vader_analyzer


def _get_finbert(model_path: Optional[Path] = None):
    """
    Lazy load FinBERT sentiment model.
    
    Args:
        model_path: Path to local model. If None, uses default location or downloads.
    """
    global _finbert_model, _finbert_tokenizer, _device
    
    if _finbert_model is None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Try local path first, then HuggingFace
        if model_path is None:
            model_path = Path(__file__).parent.parent.parent / "models" / "transformers" / "finbert-sentiment"
        
        if model_path.exists():
            model_id = str(model_path)
        else:
            model_id = "yiyanghkust/finbert-tone"
            print(f"Loading FinBERT from HuggingFace: {model_id}")
        
        _finbert_tokenizer = AutoTokenizer.from_pretrained(model_id)
        _finbert_model = AutoModelForSequenceClassification.from_pretrained(model_id)
        _finbert_model.to(_device)
        _finbert_model.eval()
    
    return _finbert_model, _finbert_tokenizer, _device


def get_vader_sentiment(text: str) -> Dict[str, float]:
    """
    Calculate VADER sentiment scores.
    
    Returns:
        Dictionary with 'neg', 'neu', 'pos', and 'compound' scores.
        compound: normalized score between -1 (most negative) and +1 (most positive)
    """
    analyzer = _get_vader()
    scores = analyzer.polarity_scores(text)
    return {
        "vader_negative": scores["neg"],
        "vader_neutral": scores["neu"],
        "vader_positive": scores["pos"],
        "vader_compound": scores["compound"]
    }


def get_finbert_sentiment(
    text: str,
    model_path: Optional[Path] = None
) -> Dict[str, float]:
    """
    Calculate FinBERT sentiment with confidence scores.
    
    The model outputs logits for [Negative, Neutral, Positive].
    We return softmax probabilities as confidence/intensity measures.
    
    Hypothesis: High confidence = High Sentiment Intensity
    
    Returns:
        Dictionary with class probabilities and predicted class
    """
    import torch
    import torch.nn.functional as F
    
    model, tokenizer, device = _get_finbert(model_path)
    
    # Tokenize
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=True
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Inference
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = F.softmax(logits, dim=-1).cpu().numpy()[0]
    
    # FinBERT-tone labels: [Negative, Neutral, Positive]
    predicted_class = int(np.argmax(probs))
    confidence = float(probs[predicted_class])
    
    return {
        "finbert_negative": float(probs[0]),
        "finbert_neutral": float(probs[1]),
        "finbert_positive": float(probs[2]),
        "finbert_predicted": predicted_class,  # 0=neg, 1=neu, 2=pos
        "finbert_confidence": confidence
    }


def normalize_vader_to_scale(compound: float) -> float:
    """
    Normalize VADER compound score (-1 to +1) to 0-1 scale.
    Maps to same scale as FinBERT for comparison.
    """
    return (compound + 1) / 2


def get_sentiment_divergence(text: str, model_path: Optional[Path] = None) -> Dict[str, float]:
    """
    Calculate the divergence between VADER and FinBERT sentiment.
    
    This measures how much the "surface" lexicon-based sentiment
    differs from the "deep" contextual sentiment.
    
    High divergence may indicate:
    - Sarcasm or irony
    - Domain-specific language (financial jargon)
    - Implicit sentiment
    
    Returns:
        Dictionary with both scores and their divergence
    """
    vader_scores = get_vader_sentiment(text)
    finbert_scores = get_finbert_sentiment(text, model_path)
    
    # Normalize VADER compound to 0-1 scale
    vader_normalized = normalize_vader_to_scale(vader_scores["vader_compound"])
    
    # Get FinBERT "sentiment score" as weighted probability
    # Positive contributes positively, negative contributes negatively
    finbert_sentiment = (
        finbert_scores["finbert_positive"] - finbert_scores["finbert_negative"]
    )
    finbert_normalized = (finbert_sentiment + 1) / 2  # Normalize to 0-1
    
    # Calculate divergence
    divergence = abs(vader_normalized - finbert_normalized)
    
    return {
        **vader_scores,
        **finbert_scores,
        "vader_normalized": vader_normalized,
        "finbert_normalized": finbert_normalized,
        "sentiment_divergence": divergence
    }


def get_sentiment_intensity(text: str, model_path: Optional[Path] = None) -> Dict[str, float]:
    """
    Calculate sentiment intensity metrics.
    
    Intensity is measured by:
    1. VADER: Absolute value of compound score (how strongly positive/negative)
    2. FinBERT: Confidence of prediction (how certain the model is)
    
    Returns:
        Dictionary with intensity metrics
    """
    vader_scores = get_vader_sentiment(text)
    finbert_scores = get_finbert_sentiment(text, model_path)
    
    # VADER intensity: absolute compound score
    vader_intensity = abs(vader_scores["vader_compound"])
    
    # FinBERT intensity: confidence of non-neutral prediction
    # Higher confidence in positive/negative = higher intensity
    finbert_intensity = max(
        finbert_scores["finbert_positive"],
        finbert_scores["finbert_negative"]
    )
    
    return {
        "vader_intensity": vader_intensity,
        "finbert_intensity": finbert_intensity,
        "avg_intensity": (vader_intensity + finbert_intensity) / 2
    }


def extract_sentiment_batch(
    texts: List[str],
    include_finbert: bool = True,
    model_path: Optional[Path] = None,
    batch_size: int = 32,
    show_progress: bool = True
) -> List[Dict[str, float]]:
    """
    Extract sentiment metrics for a batch of texts.
    
    Args:
        texts: List of text strings
        include_finbert: Whether to include FinBERT (slower but more accurate)
        model_path: Path to local FinBERT model
        batch_size: Batch size for FinBERT inference
        show_progress: Show progress bar
        
    Returns:
        List of sentiment metric dictionaries
    """
    try:
        from tqdm import tqdm
        iterator = tqdm(texts, desc="Extracting sentiment") if show_progress else texts
    except ImportError:
        iterator = texts
    
    results = []
    
    if include_finbert:
        # Batch processing for FinBERT
        import torch
        import torch.nn.functional as F
        
        model, tokenizer, device = _get_finbert(model_path)
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            # Get VADER scores (always fast)
            batch_results = [get_vader_sentiment(t) for t in batch_texts]
            
            # Batch FinBERT inference
            inputs = tokenizer(
                batch_texts,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = model(**inputs)
                probs = F.softmax(outputs.logits, dim=-1).cpu().numpy()
            
            for j, (vader_result, prob) in enumerate(zip(batch_results, probs)):
                predicted_class = int(np.argmax(prob))
                confidence = float(prob[predicted_class])
                
                vader_result.update({
                    "finbert_negative": float(prob[0]),
                    "finbert_neutral": float(prob[1]),
                    "finbert_positive": float(prob[2]),
                    "finbert_predicted": predicted_class,
                    "finbert_confidence": confidence
                })
                
                # Calculate divergence
                vader_norm = normalize_vader_to_scale(vader_result["vader_compound"])
                finbert_sentiment = float(prob[2]) - float(prob[0])
                finbert_norm = (finbert_sentiment + 1) / 2
                
                vader_result["vader_normalized"] = vader_norm
                vader_result["finbert_normalized"] = finbert_norm
                vader_result["sentiment_divergence"] = abs(vader_norm - finbert_norm)
                
                results.append(vader_result)
            
            if show_progress:
                iterator.update(len(batch_texts)) if hasattr(iterator, 'update') else None
    else:
        # VADER only (fast)
        for text in iterator:
            results.append(get_vader_sentiment(text))
    
    return results


def add_sentiment_to_dataframe(
    df,
    text_column: str = "text",
    include_finbert: bool = True,
    model_path: Optional[Path] = None,
    batch_size: int = 32,
    show_progress: bool = True
):
    """
    Add sentiment metrics as new columns to a DataFrame.
    
    Args:
        df: pandas DataFrame
        text_column: Name of the text column
        include_finbert: Whether to include FinBERT metrics
        model_path: Path to local FinBERT model
        batch_size: Batch size for FinBERT
        show_progress: Show progress bar
        
    Returns:
        DataFrame with added sentiment columns
    """
    import pandas as pd
    
    texts = df[text_column].tolist()
    sentiment_list = extract_sentiment_batch(
        texts,
        include_finbert=include_finbert,
        model_path=model_path,
        batch_size=batch_size,
        show_progress=show_progress
    )
    
    sentiment_df = pd.DataFrame(sentiment_list)
    
    return pd.concat([df.reset_index(drop=True), sentiment_df], axis=1)


# Alias for backward compatibility
add_sentiment_metrics_to_dataframe = add_sentiment_to_dataframe


def compute_sentiment_divergence(
    vader_compound: np.ndarray,
    finbert_pos_prob: np.ndarray,
) -> np.ndarray:
    """
    Vectorized computation of sentiment divergence.
    
    Args:
        vader_compound: Array of VADER compound scores (-1 to 1)
        finbert_pos_prob: Array of FinBERT positive probabilities (0 to 1)
        
    Returns:
        Array of divergence values (0 to 1)
    """
    # Normalize VADER to 0-1 scale
    vader_normalized = (vader_compound + 1) / 2
    
    # FinBERT positive probability is already 0-1
    # We use it directly as a proxy for positive sentiment intensity
    
    return np.abs(vader_normalized - finbert_pos_prob)


if __name__ == "__main__":
    # Test the sentiment metrics
    test_texts = [
        "Apple stock surged 10% after reporting record earnings!",
        "The company announced massive layoffs amid declining sales.",
        "Bitcoin is going to the moon! HODL! LFG!!!",
        "The quarterly results were in line with expectations.",
        "This is absolutely terrible news for investors.",
    ]
    
    print("Testing Sentiment Metrics:")
    print("=" * 70)
    
    for text in test_texts:
        print(f"\nText: {text}")
        print("-" * 70)
        
        # VADER only (fast test)
        vader = get_vader_sentiment(text)
        print(f"VADER compound: {vader['vader_compound']:.4f}")
        
        # Full divergence (requires FinBERT)
        try:
            full = get_sentiment_divergence(text)
            print(f"FinBERT: neg={full['finbert_negative']:.3f}, "
                  f"neu={full['finbert_neutral']:.3f}, "
                  f"pos={full['finbert_positive']:.3f}")
            print(f"Divergence: {full['sentiment_divergence']:.4f}")
        except Exception as e:
            print(f"FinBERT error: {e}")

