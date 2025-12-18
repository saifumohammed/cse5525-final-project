"""Model training and embedding utilities."""
from .embedder import (
    TFIDFEmbedder,
    TransformerEmbedder,
    SentenceTransformerEmbedder,
    EmbedderFactory,
    EMBEDDINGS_DIR,
)
from .trainer import ModelTrainer, TrainingResult
from .finetuner import TransformerFineTuner, FineTuningResult, compare_methods

__all__ = [
    "TFIDFEmbedder",
    "TransformerEmbedder",
    "SentenceTransformerEmbedder",
    "EmbedderFactory",
    "EMBEDDINGS_DIR",
    "ModelTrainer",
    "TrainingResult",
    "TransformerFineTuner",
    "FineTuningResult",
    "compare_methods",
]

