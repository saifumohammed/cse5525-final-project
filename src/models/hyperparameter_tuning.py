"""
Hyperparameter Tuning Module

Grid search and random search with:
- Loss curve tracking
- Visualization utilities
- Report generation
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
import time
import numpy as np
import pandas as pd

from sklearn.model_selection import GridSearchCV, cross_val_score, KFold, StratifiedKFold
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import make_scorer, accuracy_score, r2_score

try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


@dataclass
class TuningConfig:
    """Configuration for a single tuning run."""
    model_type: str
    task_type: str
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TuningResult:
    """Results from a single hyperparameter configuration."""
    config: TuningConfig
    cv_mean: float
    cv_std: float
    cv_scores: List[float] = field(default_factory=list)
    train_time_seconds: float = 0.0
    train_losses: List[float] = field(default_factory=list)
    val_losses: List[float] = field(default_factory=list)
    
    def to_dict(self) -> Dict:
        return {
            "model_type": self.config.model_type,
            "task_type": self.config.task_type,
            **self.config.params,
            "cv_mean": self.cv_mean,
            "cv_std": self.cv_std,
            "train_time_seconds": self.train_time_seconds,
        }


class HyperparameterTuner:
    """Hyperparameter tuning with loss tracking."""
    
    def __init__(
        self,
        n_splits: int = 5,
        random_state: int = 42,
        verbose: bool = True,
    ):
        self.n_splits = n_splits
        self.random_state = random_state
        self.verbose = verbose
        self.results: List[TuningResult] = []
    
    def _get_model(self, model_type: str, task_type: str, params: Dict) -> Any:
        """Get model instance with given parameters."""
        if model_type == "logistic":
            return LogisticRegression(
                random_state=self.random_state,
                n_jobs=-1,
                **params,
            )
        elif model_type == "ridge":
            return Ridge(
                random_state=self.random_state,
                **params,
            )
        elif model_type == "xgboost":
            if not HAS_XGBOOST:
                raise ImportError("xgboost is required for XGBoost models")
            if task_type == "classification":
                return XGBClassifier(
                    random_state=self.random_state,
                    use_label_encoder=False,
                    eval_metric="logloss",
                    **params,
                )
            else:
                return XGBRegressor(
                    random_state=self.random_state,
                    **params,
                )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def _get_cv(self, task_type: str):
        """Get cross-validation splitter."""
        if task_type == "classification":
            return StratifiedKFold(
                n_splits=self.n_splits,
                shuffle=True,
                random_state=self.random_state,
            )
        return KFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.random_state,
        )
    
    def _evaluate_config(
        self,
        X: np.ndarray,
        y: np.ndarray,
        model_type: str,
        task_type: str,
        params: Dict,
        track_loss: bool = False,
    ) -> TuningResult:
        """Evaluate a single hyperparameter configuration."""
        config = TuningConfig(
            model_type=model_type,
            task_type=task_type,
            params=params.copy(),
        )
        
        model = self._get_model(model_type, task_type, params)
        cv = self._get_cv(task_type)
        scoring = "accuracy" if task_type == "classification" else "r2"
        
        start_time = time.time()
        
        cv_scores = cross_val_score(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
        
        train_time = time.time() - start_time
        
        result = TuningResult(
            config=config,
            cv_mean=cv_scores.mean(),
            cv_std=cv_scores.std(),
            cv_scores=cv_scores.tolist(),
            train_time_seconds=train_time,
        )
        
        if self.verbose:
            print(f"  {params} -> CV: {result.cv_mean:.4f} (+/- {result.cv_std:.4f})")
        
        return result
    
    def grid_search(
        self,
        X: np.ndarray,
        y: np.ndarray,
        model_type: str,
        task_type: str,
        param_grid: Dict[str, List],
        track_loss: bool = False,
    ) -> List[TuningResult]:
        """
        Run grid search over parameter combinations.
        
        Args:
            X: Feature matrix
            y: Target vector
            model_type: Model type (logistic, ridge, xgboost)
            task_type: Task type (classification, regression)
            param_grid: Dict of parameter names to lists of values
            track_loss: Whether to track training/validation loss
            
        Returns:
            List of TuningResult for each configuration
        """
        from itertools import product
        
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())
        
        results = []
        
        for values in product(*param_values):
            params = dict(zip(param_names, values))
            
            try:
                result = self._evaluate_config(
                    X, y, model_type, task_type, params, track_loss
                )
                results.append(result)
                self.results.append(result)
            except Exception as e:
                if self.verbose:
                    print(f"  Error with {params}: {e}")
        
        return results
    
    def get_best_result(self) -> Optional[TuningResult]:
        """Get the best result from all runs."""
        if not self.results:
            return None
        return max(self.results, key=lambda r: r.cv_mean)
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert all results to DataFrame."""
        return pd.DataFrame([r.to_dict() for r in self.results])


def plot_loss_curves(
    results: List[TuningResult],
    title: str = "Training Loss Curves",
    save_path: Optional[Path] = None,
):
    """Plot training and validation loss curves."""
    if not HAS_MATPLOTLIB:
        print("matplotlib is required for plotting")
        return
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for result in results:
        if result.train_losses:
            label = str(result.config.params)
            ax.plot(result.train_losses, label=f"Train: {label}")
        if result.val_losses:
            ax.plot(result.val_losses, linestyle="--", label=f"Val: {label}")
    
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    
    plt.close()


def plot_hyperparameter_effects(
    results: List[TuningResult],
    param_name: str,
    title: str = "Hyperparameter Effect",
    save_path: Optional[Path] = None,
):
    """Plot effect of a single hyperparameter on performance."""
    if not HAS_MATPLOTLIB:
        print("matplotlib is required for plotting")
        return
    
    # Filter results that have this parameter
    filtered = [r for r in results if param_name in r.config.params]
    
    if not filtered:
        print(f"No results found with parameter: {param_name}")
        return
    
    param_values = [r.config.params[param_name] for r in filtered]
    cv_means = [r.cv_mean for r in filtered]
    cv_stds = [r.cv_std for r in filtered]
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    ax.errorbar(
        range(len(param_values)),
        cv_means,
        yerr=cv_stds,
        marker="o",
        capsize=5,
        capthick=2,
    )
    
    ax.set_xticks(range(len(param_values)))
    ax.set_xticklabels([str(v) for v in param_values], rotation=45)
    ax.set_xlabel(param_name)
    ax.set_ylabel("CV Score")
    ax.set_title(title)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    
    plt.close()


def plot_hyperparameter_heatmap(
    results: List[TuningResult],
    param1: str,
    param2: str,
    title: str = "Hyperparameter Heatmap",
    save_path: Optional[Path] = None,
):
    """Plot heatmap for two hyperparameters."""
    if not HAS_MATPLOTLIB:
        print("matplotlib is required for plotting")
        return
    
    import seaborn as sns
    
    # Filter and pivot data
    data = []
    for r in results:
        if param1 in r.config.params and param2 in r.config.params:
            data.append({
                param1: r.config.params[param1],
                param2: r.config.params[param2],
                "cv_mean": r.cv_mean,
            })
    
    if not data:
        print(f"No results found with parameters: {param1}, {param2}")
        return
    
    df = pd.DataFrame(data)
    pivot = df.pivot(index=param1, columns=param2, values="cv_mean")
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="viridis", ax=ax)
    ax.set_title(title)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    
    plt.close()


def generate_tuning_report(
    results: List[TuningResult],
    output_path: Optional[Path] = None,
) -> str:
    """Generate a text report of tuning results."""
    if not results:
        return "No results to report."
    
    lines = [
        "=" * 60,
        "HYPERPARAMETER TUNING REPORT",
        "=" * 60,
        "",
    ]
    
    # Best result
    best = max(results, key=lambda r: r.cv_mean)
    lines.append("BEST CONFIGURATION:")
    lines.append(f"  Model: {best.config.model_type}")
    lines.append(f"  Task: {best.config.task_type}")
    lines.append(f"  Params: {best.config.params}")
    lines.append(f"  CV Score: {best.cv_mean:.4f} (+/- {best.cv_std:.4f})")
    lines.append(f"  Train Time: {best.train_time_seconds:.2f}s")
    lines.append("")
    
    # All results sorted by CV score
    lines.append("ALL RESULTS (sorted by CV score):")
    lines.append("-" * 60)
    
    sorted_results = sorted(results, key=lambda r: r.cv_mean, reverse=True)
    for i, r in enumerate(sorted_results, 1):
        lines.append(
            f"{i:2d}. {r.config.params} -> "
            f"CV: {r.cv_mean:.4f} (+/- {r.cv_std:.4f}) "
            f"[{r.train_time_seconds:.2f}s]"
        )
    
    lines.append("")
    lines.append("=" * 60)
    
    report = "\n".join(lines)
    
    if output_path:
        with open(output_path, "w") as f:
            f.write(report)
    
    return report


if __name__ == "__main__":
    # Test hyperparameter tuning
    np.random.seed(42)
    
    print("Testing HyperparameterTuner")
    print("=" * 60)
    
    # Generate synthetic data
    X = np.random.randn(300, 50)
    y_class = (X[:, 0] + X[:, 1] > 0).astype(int)
    y_reg = X[:, 0] * 2 + X[:, 1] + np.random.randn(300) * 0.5
    
    tuner = HyperparameterTuner(n_splits=3)
    
    # Test classification
    print("\nLogistic Regression Grid Search:")
    results = tuner.grid_search(
        X, y_class,
        model_type="logistic",
        task_type="classification",
        param_grid={
            "C": [0.01, 0.1, 1.0],
            "max_iter": [500, 1000],
        },
    )
    
    # Test regression
    print("\nRidge Regression Grid Search:")
    results = tuner.grid_search(
        X, y_reg,
        model_type="ridge",
        task_type="regression",
        param_grid={
            "alpha": [1.0, 10.0, 100.0, 1000.0],
        },
    )
    
    # Generate report
    print("\n" + generate_tuning_report(tuner.results))


