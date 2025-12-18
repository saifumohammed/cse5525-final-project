"""
Text Embedding Generation Module

Supports multiple embedding methods:
- TF-IDF: Classical sparse embeddings
- Transformer: BERT, DistilBERT, FinBERT contextual embeddings
- Sentence Transformers: SBERT for efficient dense embeddings
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Union
import numpy as np

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    import torch
    from transformers import AutoTokenizer, AutoModel
    HAS_TRANSFORMERS = True
except (ImportError, ValueError):
    HAS_TRANSFORMERS = False

try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False


PROJECT_ROOT = Path(__file__).parent.parent.parent
MODELS_DIR = PROJECT_ROOT / "models" / "transformers"
EMBEDDINGS_DIR = PROJECT_ROOT / "data" / "processed"
EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)


class BaseEmbedder(ABC):
    """Abstract base class for text embedders."""
    
    def __init__(self, name: str):
        self.name = name
    
    @abstractmethod
    def generate(self, texts: List[str], cache_key: Optional[str] = None) -> np.ndarray:
        """Generate embeddings for a list of texts."""
        pass
    
    def _get_cache_path(self, cache_key: str) -> Path:
        """Get path for cached embeddings."""
        return EMBEDDINGS_DIR / f"{cache_key}_{self.name}_embeddings.npy"
    
    def _load_cache(self, cache_key: str) -> Optional[np.ndarray]:
        """Load cached embeddings if available."""
        cache_path = self._get_cache_path(cache_key)
        if cache_path.exists():
            return np.load(cache_path)
        return None
    
    def _save_cache(self, embeddings: np.ndarray, cache_key: str):
        """Save embeddings to cache."""
        cache_path = self._get_cache_path(cache_key)
        np.save(cache_path, embeddings)


class TFIDFEmbedder(BaseEmbedder):
    """TF-IDF sparse embedding generator."""
    
    def __init__(self, max_features: int = 5000, ngram_range: tuple = (1, 2)):
        super().__init__("tfidf")
        if not HAS_SKLEARN:
            raise ImportError("scikit-learn is required for TF-IDF embeddings")
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.vectorizer = None
    
    def generate(self, texts: List[str], cache_key: Optional[str] = None) -> np.ndarray:
        """Generate TF-IDF embeddings."""
        if cache_key:
            cached = self._load_cache(cache_key)
            if cached is not None:
                return cached
        
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            stop_words="english",
            sublinear_tf=True,
        )
        
        embeddings = self.vectorizer.fit_transform(texts).toarray()
        
        if cache_key:
            self._save_cache(embeddings, cache_key)
        
        return embeddings


class TransformerEmbedder(BaseEmbedder):
    """Transformer-based contextual embedding generator."""
    
    def __init__(
        self,
        model_name: str = "bert-base",
        batch_size: int = 32,
        max_length: int = 512,
        pooling: str = "mean",
    ):
        super().__init__(model_name)
        if not HAS_TRANSFORMERS:
            raise ImportError("transformers and torch are required for Transformer embeddings")
        
        self.batch_size = batch_size
        self.max_length = max_length
        self.pooling = pooling
        
        # Try to load from local path first, then from Hugging Face
        model_path = MODELS_DIR / model_name
        if model_path.exists():
            self.tokenizer = AutoTokenizer.from_pretrained(str(model_path))
            self.model = AutoModel.from_pretrained(str(model_path))
        else:
            hf_model_map = {
                "bert-base": "bert-base-uncased",
                "distilbert-base": "distilbert-base-uncased",
                "finbert": "ProsusAI/finbert",
                "finbert-sentiment": "yiyanghkust/finbert-tone",
            }
            hf_id = hf_model_map.get(model_name, model_name)
            self.tokenizer = AutoTokenizer.from_pretrained(hf_id)
            self.model = AutoModel.from_pretrained(hf_id)
        
        self.model.eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
    
    def _pool_embeddings(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Pool token embeddings into sentence embeddings."""
        if self.pooling == "cls":
            return hidden_states[:, 0, :]
        elif self.pooling == "mean":
            mask = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
            sum_embeddings = torch.sum(hidden_states * mask, dim=1)
            sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
            return sum_embeddings / sum_mask
        else:
            raise ValueError(f"Unknown pooling method: {self.pooling}")
    
    def generate(self, texts: List[str], cache_key: Optional[str] = None) -> np.ndarray:
        """Generate transformer embeddings."""
        if cache_key:
            cached = self._load_cache(cache_key)
            if cached is not None:
                return cached
        
        all_embeddings = []
        
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                batch_texts = texts[i:i + self.batch_size]
                
                encoded = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                
                outputs = self.model(**encoded)
                hidden_states = outputs.last_hidden_state
                
                pooled = self._pool_embeddings(hidden_states, encoded["attention_mask"])
                all_embeddings.append(pooled.cpu().numpy())
        
        embeddings = np.vstack(all_embeddings)
        
        if cache_key:
            self._save_cache(embeddings, cache_key)
        
        return embeddings


class SentenceTransformerEmbedder(BaseEmbedder):
    """Sentence Transformer embedding generator (SBERT)."""
    
    def __init__(
        self,
        model_name: str = "sbert",
        batch_size: int = 64,
    ):
        super().__init__(model_name)
        if not HAS_SENTENCE_TRANSFORMERS:
            raise ImportError("sentence-transformers is required for SBERT embeddings")
        
        self.batch_size = batch_size
        
        # Model name mapping
        model_map = {
            "sbert": "all-MiniLM-L6-v2",
            "sbert-mpnet": "all-mpnet-base-v2",
            "sbert-minilm": "all-MiniLM-L6-v2",
        }
        
        hf_model = model_map.get(model_name, model_name)
        
        # Try local path first
        local_path = PROJECT_ROOT / "models" / "sentence_transformers" / model_name
        if local_path.exists():
            self.model = SentenceTransformer(str(local_path))
        else:
            self.model = SentenceTransformer(hf_model)
    
    def generate(self, texts: List[str], cache_key: Optional[str] = None) -> np.ndarray:
        """Generate sentence embeddings."""
        if cache_key:
            cached = self._load_cache(cache_key)
            if cached is not None:
                return cached
        
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
        )
        
        if cache_key:
            self._save_cache(embeddings, cache_key)
        
        return embeddings


class EmbedderFactory:
    """Factory for creating embedders."""
    
    @staticmethod
    def get_embedder(
        embedding_type: str,
        **kwargs,
    ) -> BaseEmbedder:
        """
        Get an embedder instance.
        
        Args:
            embedding_type: Type of embedding (tfidf, bert-base, sbert, etc.)
            **kwargs: Additional arguments for the embedder
            
        Returns:
            Embedder instance
        """
        if embedding_type == "tfidf":
            return TFIDFEmbedder(**kwargs)
        elif embedding_type.startswith("sbert"):
            return SentenceTransformerEmbedder(embedding_type, **kwargs)
        else:
            return TransformerEmbedder(embedding_type, **kwargs)
    
    @staticmethod
    def list_embeddings() -> List[str]:
        """List available embedding types."""
        return [
            "tfidf",
            "bert-base",
            "distilbert-base",
            "finbert",
            "finbert-sentiment",
            "sbert",
            "sbert-mpnet",
        ]


if __name__ == "__main__":
    # Test embedders
    test_texts = [
        "Apple Inc. announced record profits today.",
        "Bitcoin surged 10% following positive news.",
        "Cozy apartment in Manhattan with great views.",
    ]
    
    print("Testing Embedders")
    print("=" * 60)
    
    # Test TF-IDF
    print("\nTF-IDF Embedder:")
    try:
        embedder = TFIDFEmbedder(max_features=100)
        embeddings = embedder.generate(test_texts)
        print(f"  Shape: {embeddings.shape}")
    except Exception as e:
        print(f"  Error: {e}")
    
    # Test SBERT
    print("\nSBERT Embedder:")
    try:
        embedder = SentenceTransformerEmbedder()
        embeddings = embedder.generate(test_texts)
        print(f"  Shape: {embeddings.shape}")
    except Exception as e:
        print(f"  Error: {e}")

