"""
Transformer Fine-tuning Module

Fine-tunes transformer models (DistilBERT, BERT) for classification and regression tasks.
Unlike frozen embeddings, fine-tuning allows the model to adapt its representations
to domain-specific vocabulary (e.g., crypto slang like "HODL", "moon", "rekt").
"""

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd

os.environ["TOKENIZERS_PARALLELISM"] = "false"

try:
    import torch
    from torch.utils.data import Dataset
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
        Trainer,
        TrainingArguments,
        EarlyStoppingCallback,
    )
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score

    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


PROJECT_ROOT = Path(__file__).parent.parent.parent
MODELS_DIR = PROJECT_ROOT / "models" / "finetuned"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class FineTuningResult:
    """Container for fine-tuning results."""

    model_name: str
    task_type: str
    dataset: str

    # Performance metrics
    accuracy: float = 0.0
    f1: float = 0.0
    r2: float = 0.0

    # Training info
    train_time_seconds: float = 0.0
    n_epochs: int = 0
    n_samples: int = 0

    # Additional info
    fog_bin: Optional[str] = None
    fog_mean: float = 0.0

    def to_dict(self) -> Dict:
        return {
            "model_name": self.model_name,
            "task_type": self.task_type,
            "dataset": self.dataset,
            "accuracy": self.accuracy,
            "f1": self.f1,
            "r2": self.r2,
            "train_time_seconds": self.train_time_seconds,
            "n_epochs": self.n_epochs,
            "n_samples": self.n_samples,
            "fog_bin": self.fog_bin,
            "fog_mean": self.fog_mean,
        }


class TextDataset(Dataset):
    """PyTorch Dataset for text classification/regression."""

    def __init__(
        self,
        texts: List[str],
        labels: np.ndarray,
        tokenizer,
        max_length: int = 128,
    ):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": torch.tensor(
                label,
                dtype=(
                    torch.long if isinstance(label, (int, np.integer)) else torch.float
                ),
            ),
        }


class TransformerFineTuner:
    """
    Fine-tunes transformer models for classification and regression tasks.

    Unlike frozen embeddings + LogisticRegression, this approach updates
    the transformer weights during training, allowing adaptation to
    domain-specific vocabulary.
    """

    MODEL_MAP = {
        "distilbert": "distilbert-base-uncased",
        "bert": "bert-base-uncased",
        "roberta": "roberta-base",
    }

    def __init__(
        self,
        model_name: str = "distilbert",
        max_length: int = 128,
        batch_size: int = 16,
        learning_rate: float = 1e-5,  # Lower LR for more stable training
        num_epochs: int = 8,
        early_stopping_patience: int = 2,
        warmup_ratio: float = 0.1,  # 10% warmup
        random_state: int = 42,
        verbose: bool = True,
    ):
        if not HAS_TRANSFORMERS:
            raise ImportError("transformers and torch are required for fine-tuning")

        self.model_name = model_name
        self.hf_model_name = self.MODEL_MAP.get(model_name, model_name)
        self.max_length = max_length
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.early_stopping_patience = early_stopping_patience
        self.warmup_ratio = warmup_ratio
        self.random_state = random_state
        self.verbose = verbose

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = None
        self.model = None

    def _compute_metrics_classification(self, eval_pred):
        """Compute metrics for classification tasks."""
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)

        return {
            "accuracy": accuracy_score(labels, predictions),
            "f1": f1_score(labels, predictions, average="weighted"),
        }

    def _compute_metrics_regression(self, eval_pred):
        """Compute metrics for regression tasks."""
        predictions, labels = eval_pred
        predictions = predictions.squeeze()

        return {
            "r2": r2_score(labels, predictions),
            "rmse": np.sqrt(mean_squared_error(labels, predictions)),
        }

    def train_and_evaluate(
        self,
        texts: List[str],
        labels: np.ndarray,
        task_type: str = "classification",
        dataset_name: str = "dataset",
        test_size: float = 0.2,
        fog_bin: Optional[str] = None,
        fog_mean: float = 0.0,
    ) -> FineTuningResult:
        """
        Fine-tune transformer and evaluate on held-out test set.

        Args:
            texts: List of input texts
            labels: Target labels (int for classification, float for regression)
            task_type: "classification" or "regression"
            dataset_name: Name of dataset for logging
            test_size: Fraction of data for testing
            fog_bin: Optional fog index bin label
            fog_mean: Mean fog index for this data

        Returns:
            FineTuningResult with metrics
        """
        start_time = time.time()

        # Determine number of labels
        if task_type == "classification":
            num_labels = len(np.unique(labels))
            labels = labels.astype(int)
        else:
            num_labels = 1
            labels = labels.astype(float)

        # Split data
        train_texts, test_texts, train_labels, test_labels = train_test_split(
            texts,
            labels,
            test_size=test_size,
            random_state=self.random_state,
            stratify=labels if task_type == "classification" else None,
        )

        # Further split train into train/val for early stopping
        train_texts, val_texts, train_labels, val_labels = train_test_split(
            train_texts,
            train_labels,
            test_size=0.1,
            random_state=self.random_state,
            stratify=train_labels if task_type == "classification" else None,
        )

        if self.verbose:
            print(
                f"  Train: {len(train_texts)}, Val: {len(val_texts)}, Test: {len(test_texts)}"
            )

        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(self.hf_model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.hf_model_name,
            num_labels=num_labels,
            problem_type=(
                "single_label_classification"
                if task_type == "classification"
                else "regression"
            ),
        )
        self.model.to(self.device)

        # Create datasets
        train_dataset = TextDataset(
            train_texts, train_labels, self.tokenizer, self.max_length
        )
        val_dataset = TextDataset(
            val_texts, val_labels, self.tokenizer, self.max_length
        )
        test_dataset = TextDataset(
            test_texts, test_labels, self.tokenizer, self.max_length
        )

        # Training arguments
        output_dir = MODELS_DIR / f"{dataset_name}_{self.model_name}_{fog_bin or 'all'}"

        training_args = TrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=self.num_epochs,
            per_device_train_batch_size=self.batch_size,
            per_device_eval_batch_size=self.batch_size,
            learning_rate=self.learning_rate,
            weight_decay=0.01,
            warmup_ratio=self.warmup_ratio,
            label_smoothing_factor=0.1 if task_type == "classification" else 0.0,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            logging_steps=50,
            logging_dir=str(output_dir / "logs"),
            report_to="none",
            seed=self.random_state,
            disable_tqdm=not self.verbose,
        )

        # Compute metrics function
        compute_metrics = (
            self._compute_metrics_classification
            if task_type == "classification"
            else self._compute_metrics_regression
        )

        # Initialize trainer with early stopping
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            compute_metrics=compute_metrics,
            callbacks=[
                EarlyStoppingCallback(
                    early_stopping_patience=self.early_stopping_patience
                )
            ],
        )

        # Train
        if self.verbose:
            print(f"  Training {self.model_name} on {self.device}...")

        trainer.train()

        # Evaluate on test set
        test_results = trainer.evaluate(test_dataset)

        train_time = time.time() - start_time

        # Build result
        result = FineTuningResult(
            model_name=f"{self.model_name}_finetuned",
            task_type=task_type,
            dataset=dataset_name,
            train_time_seconds=train_time,
            n_epochs=self.num_epochs,
            n_samples=len(texts),
            fog_bin=fog_bin,
            fog_mean=fog_mean,
        )

        if task_type == "classification":
            result.accuracy = test_results.get("eval_accuracy", 0.0)
            result.f1 = test_results.get("eval_f1", 0.0)
        else:
            result.r2 = test_results.get("eval_r2", 0.0)

        if self.verbose:
            metric = result.accuracy if task_type == "classification" else result.r2
            metric_name = "accuracy" if task_type == "classification" else "r2"
            print(
                f"  {self.model_name} fine-tuned: {metric_name}={metric:.4f} (time={train_time:.1f}s)"
            )

        # Cleanup to free memory
        del self.model
        del self.tokenizer
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

        return result


def compare_methods(
    texts: List[str],
    labels: np.ndarray,
    task_type: str = "classification",
    dataset_name: str = "dataset",
    fog_bin: Optional[str] = None,
    fog_mean: float = 0.0,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Compare TF-IDF, frozen SBERT, and fine-tuned DistilBERT.

    Args:
        texts: Input texts
        labels: Target labels
        task_type: "classification" or "regression"
        dataset_name: Name for logging
        fog_bin: Optional fog index bin
        fog_mean: Mean fog index
        verbose: Print progress

    Returns:
        DataFrame with comparison results
    """
    from src.models.embedder import TFIDFEmbedder, SentenceTransformerEmbedder
    from src.models.trainer import ModelTrainer

    results = []

    # Determine domain from task type for trainer
    domain_map = {
        "classification": "finance",  # Default for classification
        "regression": "real_estate",
    }
    domain = domain_map[task_type]

    # 1. TF-IDF + Logistic/Ridge
    if verbose:
        print(
            f"\n  [1/3] TF-IDF + {'LogReg' if task_type == 'classification' else 'Ridge'}..."
        )

    start = time.time()
    tfidf_embedder = TFIDFEmbedder(max_features=5000)
    tfidf_embeddings = tfidf_embedder.generate(texts)

    trainer = ModelTrainer(n_splits=5, random_state=42)
    tfidf_result = trainer.train_and_evaluate(
        tfidf_embeddings,
        labels,
        domain=domain,
        embedding_type="tfidf",
    )
    tfidf_time = time.time() - start

    results.append(
        {
            "method": "tfidf",
            "dataset": dataset_name,
            "fog_bin": fog_bin,
            "fog_mean": fog_mean,
            "accuracy": tfidf_result.accuracy,
            "f1": tfidf_result.f1,
            "r2": tfidf_result.r2,
            "cv_mean": tfidf_result.cv_mean,
            "train_time_seconds": tfidf_time,
            "n_samples": len(texts),
        }
    )

    if verbose:
        metric = (
            tfidf_result.accuracy if task_type == "classification" else tfidf_result.r2
        )
        print(f"    TF-IDF: {metric:.4f} ({tfidf_time:.1f}s)")

    # 2. SBERT (frozen) + Logistic/Ridge
    if verbose:
        print(
            f"  [2/3] SBERT (frozen) + {'LogReg' if task_type == 'classification' else 'Ridge'}..."
        )

    start = time.time()
    sbert_embedder = SentenceTransformerEmbedder()
    sbert_embeddings = sbert_embedder.generate(texts)

    sbert_result = trainer.train_and_evaluate(
        sbert_embeddings,
        labels,
        domain=domain,
        embedding_type="sbert",
    )
    sbert_time = time.time() - start

    results.append(
        {
            "method": "sbert_frozen",
            "dataset": dataset_name,
            "fog_bin": fog_bin,
            "fog_mean": fog_mean,
            "accuracy": sbert_result.accuracy,
            "f1": sbert_result.f1,
            "r2": sbert_result.r2,
            "cv_mean": sbert_result.cv_mean,
            "train_time_seconds": sbert_time,
            "n_samples": len(texts),
        }
    )

    if verbose:
        metric = (
            sbert_result.accuracy if task_type == "classification" else sbert_result.r2
        )
        print(f"    SBERT frozen: {metric:.4f} ({sbert_time:.1f}s)")

    # 3. DistilBERT (fine-tuned)
    if verbose:
        print(f"  [3/3] DistilBERT (fine-tuned)...")

    finetuner = TransformerFineTuner(
        model_name="distilbert",
        batch_size=16,
        learning_rate=1e-5,
        num_epochs=8,
        early_stopping_patience=2,
        warmup_ratio=0.1,
        verbose=verbose,
    )

    ft_result = finetuner.train_and_evaluate(
        texts,
        labels,
        task_type=task_type,
        dataset_name=dataset_name,
        fog_bin=fog_bin,
        fog_mean=fog_mean,
    )

    results.append(
        {
            "method": "distilbert_finetuned",
            "dataset": dataset_name,
            "fog_bin": fog_bin,
            "fog_mean": fog_mean,
            "accuracy": ft_result.accuracy,
            "f1": ft_result.f1,
            "r2": ft_result.r2,
            "cv_mean": 0.0,  # No CV for fine-tuning (too expensive)
            "train_time_seconds": ft_result.train_time_seconds,
            "n_samples": len(texts),
        }
    )

    return pd.DataFrame(results)


if __name__ == "__main__":
    # Quick test
    import sys

    sys.path.insert(0, str(PROJECT_ROOT))

    from src.data.loader import DataLoaderFactory

    print("Testing TransformerFineTuner")
    print("=" * 60)

    # Load small sample
    loader = DataLoaderFactory.get_loader("financial_phrasebank")
    df = loader.get_data().sample(200, random_state=42)

    texts = df["text"].tolist()
    labels = df["target"].values

    # Compare methods
    results_df = compare_methods(
        texts,
        labels,
        task_type="classification",
        dataset_name="financial_phrasebank_test",
    )

    print("\nResults:")
    print(results_df.to_string())
