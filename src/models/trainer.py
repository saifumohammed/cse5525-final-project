"""
Model Training and Evaluation Module

Handles training and cross-validation for:
- Classification tasks (Finance, Crypto, Baselines)
- Regression tasks (Real Estate)
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import time
import numpy as np

from sklearn.model_selection import (
    cross_val_score,
    StratifiedKFold,
    KFold,
    train_test_split,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    r2_score,
    mean_squared_error,
)


@dataclass
class TrainingResult:
    """Container for training results."""
    
    domain: str
    embedding_type: str
    complexity_bin: Optional[str] = None
    
    # Cross-validation scores
    cv_scores: List[float] = field(default_factory=list)
    cv_mean: float = 0.0
    cv_std: float = 0.0
    
    # Test metrics (classification)
    accuracy: float = 0.0
    f1: float = 0.0
    
    # Test metrics (regression)
    r2: float = 0.0
    rmse: float = 0.0
    
    # Timing
    train_time_seconds: float = 0.0
    
    # Additional info
    n_samples: int = 0
    n_features: int = 0
    
    def to_dict(self) -> Dict:
        return {
            "domain": self.domain,
            "embedding_type": self.embedding_type,
            "complexity_bin": self.complexity_bin,
            "cv_mean": self.cv_mean,
            "cv_std": self.cv_std,
            "accuracy": self.accuracy,
            "f1": self.f1,
            "r2": self.r2,
            "rmse": self.rmse,
            "train_time_seconds": self.train_time_seconds,
            "n_samples": self.n_samples,
            "n_features": self.n_features,
        }


class ModelTrainer:
    """Unified trainer for classification and regression tasks."""
    
    DOMAIN_TASK_MAP = {
        "finance": "classification",
        "crypto": "classification",
        "real_estate": "regression",
        "baseline": "classification",
    }
    
    def __init__(
        self,
        n_splits: int = 5,
        random_state: int = 42,
        test_size: float = 0.2,
    ):
        self.n_splits = n_splits
        self.random_state = random_state
        self.test_size = test_size
    
    def _get_model(self, task_type: str, embedding_dim: int):
        """Get appropriate model for the task type."""
        if task_type == "classification":
            # Use moderate regularization - C=1.0 works well for both sparse and dense
            return LogisticRegression(
                C=1.0,
                max_iter=1000,
                random_state=self.random_state,
                n_jobs=1,  # Avoid parallelism issues with tokenizers
            )
        else:
            # For regression, use moderate regularization
            return Ridge(
                alpha=100,
                random_state=self.random_state,
            )
    
    def _get_cv_splitter(self, task_type: str, has_timestamps: bool = False):
        """Get appropriate cross-validation splitter."""
        if task_type == "classification":
            return StratifiedKFold(
                n_splits=self.n_splits,
                shuffle=True,
                random_state=self.random_state,
            )
        else:
            return KFold(
                n_splits=self.n_splits,
                shuffle=True,
                random_state=self.random_state,
            )
    
    def train_and_evaluate(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        domain: str,
        embedding_type: str,
        complexity_bin: Optional[str] = None,
        has_timestamps: bool = False,
    ) -> TrainingResult:
        """
        Train and evaluate a model using cross-validation.
        
        Args:
            X: Feature matrix (embeddings)
            Y: Target vector
            domain: Domain name (finance, crypto, real_estate, baseline)
            embedding_type: Type of embedding used
            complexity_bin: Optional complexity bin label
            has_timestamps: Whether data has temporal structure
            
        Returns:
            TrainingResult with all metrics
        """
        task_type = self.DOMAIN_TASK_MAP.get(domain, "classification")
        
        result = TrainingResult(
            domain=domain,
            embedding_type=embedding_type,
            complexity_bin=complexity_bin,
            n_samples=len(Y),
            n_features=X.shape[1] if X.ndim > 1 else 1,
        )
        
        # Get model and CV splitter
        model = self._get_model(task_type, X.shape[1] if X.ndim > 1 else 1)
        cv = self._get_cv_splitter(task_type, has_timestamps)
        
        # Set scoring metric
        scoring = "accuracy" if task_type == "classification" else "r2"
        
        # Cross-validation
        start_time = time.time()
        
        try:
            cv_scores = cross_val_score(
                model, X, Y,
                cv=cv,
                scoring=scoring,
                n_jobs=-1,
            )
            
            result.cv_scores = cv_scores.tolist()
            result.cv_mean = cv_scores.mean()
            result.cv_std = cv_scores.std()
            
        except Exception as e:
            print(f"Cross-validation error: {e}")
            result.cv_mean = 0.0
            result.cv_std = 0.0
        
        # Train/test split for additional metrics
        try:
            X_train, X_test, Y_train, Y_test = train_test_split(
                X, Y,
                test_size=self.test_size,
                random_state=self.random_state,
                stratify=Y if task_type == "classification" else None,
            )
            
            model.fit(X_train, Y_train)
            Y_pred = model.predict(X_test)
            
            if task_type == "classification":
                result.accuracy = accuracy_score(Y_test, Y_pred)
                result.f1 = f1_score(Y_test, Y_pred, average="weighted")
            else:
                result.r2 = r2_score(Y_test, Y_pred)
                result.rmse = np.sqrt(mean_squared_error(Y_test, Y_pred))
        
        except Exception as e:
            print(f"Train/test evaluation error: {e}")
        
        result.train_time_seconds = time.time() - start_time
        
        return result
    
    def compare_embeddings(
        self,
        embeddings_dict: Dict[str, np.ndarray],
        Y: np.ndarray,
        domain: str,
    ) -> List[TrainingResult]:
        """
        Compare multiple embedding types on the same task.
        
        Args:
            embeddings_dict: Dict mapping embedding names to matrices
            Y: Target vector
            domain: Domain name
            
        Returns:
            List of TrainingResult for each embedding type
        """
        results = []
        
        for emb_name, X in embeddings_dict.items():
            result = self.train_and_evaluate(
                X, Y,
                domain=domain,
                embedding_type=emb_name,
            )
            results.append(result)
            
            print(f"{emb_name}: CV={result.cv_mean:.4f} (+/- {result.cv_std:.4f})")
        
        return results


if __name__ == "__main__":
    # Test trainer with synthetic data
    np.random.seed(42)
    
    print("Testing ModelTrainer")
    print("=" * 60)
    
    # Classification test
    print("\nClassification Test:")
    X = np.random.randn(500, 100)
    Y = (X[:, 0] + X[:, 1] > 0).astype(int)
    
    trainer = ModelTrainer()
    result = trainer.train_and_evaluate(
        X, Y,
        domain="finance",
        embedding_type="test_embedding",
    )
    
    print(f"  CV Mean: {result.cv_mean:.4f}")
    print(f"  Accuracy: {result.accuracy:.4f}")
    print(f"  F1: {result.f1:.4f}")
    
    # Regression test
    print("\nRegression Test:")
    Y_reg = X[:, 0] * 2 + X[:, 1] + np.random.randn(500) * 0.5
    
    result = trainer.train_and_evaluate(
        X, Y_reg,
        domain="real_estate",
        embedding_type="test_embedding",
    )
    
    print(f"  CV Mean (R2): {result.cv_mean:.4f}")
    print(f"  R2: {result.r2:.4f}")
    print(f"  RMSE: {result.rmse:.4f}")

