"""
TASK-3.3: Semantic Complexity Threshold Scanner

Answers RQ2: At what level of semantic complexity do Transformers
justify their computational cost over classical methods?

Key concepts from doc.md:
- "140-word boundary": Text length where Transformers excel
- "Semantic complexity threshold": Multidimensional tipping point
- Cost-effectiveness: 8,200x compute cost for ~10% accuracy gain

This module:
1. Bins samples by semantic complexity scores
2. Calculates performance delta (Transformer - Classical)
3. Computes ROI based on cost ratios
4. Identifies the "breakeven point"
"""

from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class ThresholdResult:
    """Container for threshold analysis results."""

    complexity_metric: str
    bin_label: str
    bin_range: Tuple[float, float]
    n_samples: int

    # Performance by method
    classical_score: float
    transformer_score: float
    performance_delta: float  # transformer - classical

    # Cost analysis
    classical_cost: float
    transformer_cost: float
    cost_ratio: float  # transformer / classical

    # ROI
    roi: float  # performance_delta / cost_ratio
    breakeven: bool  # whether transformer is justified

    def to_dict(self) -> Dict:
        return {
            "complexity_metric": self.complexity_metric,
            "bin_label": self.bin_label,
            "bin_min": self.bin_range[0],
            "bin_max": self.bin_range[1],
            "n_samples": self.n_samples,
            "classical_score": self.classical_score,
            "transformer_score": self.transformer_score,
            "performance_delta": self.performance_delta,
            "cost_ratio": self.cost_ratio,
            "roi": self.roi,
            "breakeven": self.breakeven,
        }


# Default cost estimates from doc.md Table 1
DEFAULT_COSTS = {
    "tfidf": 6_000_000,  # ~6 Million FLOPs
    "logistic_regression": 6_000_000,
    "bert-base": 22_619_000_000,  # ~22,619 Million FLOPs (seq=128)
    "bert-512": 98_007_000_000,  # ~98,007 Million FLOPs (seq=512)
    "distilbert-base": 49_367_000_000,  # ~49,367 Million FLOPs
    "finbert": 22_619_000_000,  # Same architecture as BERT
}


def create_complexity_bins(
    scores: np.ndarray,
    n_bins: int = 3,
    method: str = "quantile",
    custom_thresholds: Optional[List[float]] = None,
) -> Tuple[np.ndarray, List[Tuple[str, float, float]]]:
    """
    Bin samples by complexity score.

    Args:
        scores: Array of complexity scores
        n_bins: Number of bins
        method: "quantile" (equal samples) or "equal" (equal width)
        custom_thresholds: Custom bin edges (overrides n_bins)

    Returns:
        Tuple of (bin_labels array, list of (label, min, max))
    """
    if custom_thresholds is not None:
        bins = [-np.inf] + list(custom_thresholds) + [np.inf]
        labels = [f"Bin_{i}" for i in range(len(bins) - 1)]
    elif method == "quantile":
        bins = np.percentile(scores, np.linspace(0, 100, n_bins + 1))
        labels = ["Low", "Medium", "High"][:n_bins]
        if n_bins > 3:
            labels = [f"Q{i+1}" for i in range(n_bins)]
    else:  # equal width
        bins = np.linspace(scores.min(), scores.max(), n_bins + 1)
        labels = [f"Bin_{i}" for i in range(n_bins)]

    # Create bin labels
    bin_indices = np.digitize(scores, bins[1:-1])
    bin_labels = np.array([labels[min(i, len(labels) - 1)] for i in bin_indices])

    # Get bin ranges
    bin_info = []
    for i, label in enumerate(labels):
        mask = bin_labels == label
        if mask.any():
            bin_min = scores[mask].min()
            bin_max = scores[mask].max()
            bin_info.append((label, bin_min, bin_max))

    return bin_labels, bin_info


def calculate_performance_delta(
    classical_scores: Dict[str, float],
    transformer_scores: Dict[str, float],
    metric: str = "accuracy",
) -> Dict[str, float]:
    """
    Calculate performance difference between Transformer and Classical methods.

    Args:
        classical_scores: Dict of {bin_label: score} for classical method
        transformer_scores: Dict of {bin_label: score} for transformer
        metric: Performance metric being compared

    Returns:
        Dict of {bin_label: delta} where delta = transformer - classical
    """
    deltas = {}
    for bin_label in classical_scores:
        if bin_label in transformer_scores:
            deltas[bin_label] = (
                transformer_scores[bin_label] - classical_scores[bin_label]
            )
    return deltas


def calculate_roi(
    performance_delta: float,
    cost_ratio: float,
    baseline_performance: float = 0.5,
) -> float:
    """
    Calculate Return on Investment for using Transformer over Classical.

    ROI = (Performance Gain / Cost Increase)

    Normalized: ROI = (delta / baseline) / log(cost_ratio)

    Args:
        performance_delta: Accuracy/F1 improvement (transformer - classical)
        cost_ratio: Compute cost ratio (transformer / classical)
        baseline_performance: Baseline performance for normalization

    Returns:
        ROI score (higher = better value)
    """
    if cost_ratio <= 1 or baseline_performance <= 0:
        return float("inf") if performance_delta > 0 else 0

    # Relative improvement
    relative_gain = performance_delta / baseline_performance

    # Log cost ratio (since costs differ by orders of magnitude)
    log_cost = np.log10(cost_ratio)

    # ROI: gain per unit of log-cost
    roi = relative_gain / log_cost if log_cost > 0 else relative_gain

    return roi


def find_breakeven_threshold(
    complexity_scores: np.ndarray,
    classical_performance: np.ndarray,
    transformer_performance: np.ndarray,
    cost_ratio: float,
    min_roi: float = 0.01,
) -> Optional[float]:
    """
    Find the complexity score where Transformer ROI becomes positive.

    Args:
        complexity_scores: Array of complexity scores (sorted)
        classical_performance: Performance at each point (classical)
        transformer_performance: Performance at each point (transformer)
        cost_ratio: Cost ratio (transformer / classical)
        min_roi: Minimum ROI to consider "breakeven"

    Returns:
        Complexity score at breakeven, or None if no crossover
    """
    # Sort by complexity
    sort_idx = np.argsort(complexity_scores)
    scores = complexity_scores[sort_idx]
    classical = classical_performance[sort_idx]
    transformer = transformer_performance[sort_idx]

    # Calculate rolling ROI
    for i in range(len(scores)):
        delta = transformer[i] - classical[i]
        baseline = max(classical[i], 0.1)  # Avoid division by zero
        roi = calculate_roi(delta, cost_ratio, baseline)

        if roi >= min_roi:
            return scores[i]

    return None


class ThresholdScanner:
    """
    Scanner for identifying semantic complexity thresholds.

    Tests the hypothesis that Transformers only outperform classical
    methods above a certain complexity threshold.
    """

    def __init__(
        self,
        cost_estimates: Optional[Dict[str, float]] = None,
    ):
        """
        Initialize the scanner.

        Args:
            cost_estimates: Dict mapping model names to FLOPs estimates
        """
        self.costs = cost_estimates or DEFAULT_COSTS
        self.results: List[ThresholdResult] = []

    def scan_threshold(
        self,
        complexity_scores: np.ndarray,
        classical_scores: np.ndarray,
        transformer_scores: np.ndarray,
        complexity_metric: str,
        classical_name: str = "tfidf",
        transformer_name: str = "bert-base",
        n_bins: int = 5,
        performance_threshold: float = 0.01,
    ) -> pd.DataFrame:
        """
        Scan for threshold where Transformer beats Classical.

        Args:
            complexity_scores: Complexity metric values
            classical_scores: Performance scores for classical method
            transformer_scores: Performance scores for transformer
            complexity_metric: Name of complexity metric
            classical_name: Name of classical method (for cost lookup)
            transformer_name: Name of transformer (for cost lookup)
            n_bins: Number of complexity bins to test
            performance_threshold: Minimum delta to consider significant

        Returns:
            DataFrame with results per bin
        """
        # Get costs
        classical_cost = self.costs.get(classical_name, 1)
        transformer_cost = self.costs.get(transformer_name, 1000)
        cost_ratio = transformer_cost / classical_cost

        # Create bins
        bin_labels, bin_info = create_complexity_bins(complexity_scores, n_bins=n_bins)

        results = []

        for label, bin_min, bin_max in bin_info:
            mask = bin_labels == label
            n_samples = mask.sum()

            if n_samples < 10:
                continue

            # Average performance in this bin
            classical_avg = classical_scores[mask].mean()
            transformer_avg = transformer_scores[mask].mean()
            delta = transformer_avg - classical_avg

            # Calculate ROI
            roi = calculate_roi(delta, cost_ratio, classical_avg)
            breakeven = delta > performance_threshold and roi > 0

            result = ThresholdResult(
                complexity_metric=complexity_metric,
                bin_label=label,
                bin_range=(bin_min, bin_max),
                n_samples=n_samples,
                classical_score=classical_avg,
                transformer_score=transformer_avg,
                performance_delta=delta,
                classical_cost=classical_cost,
                transformer_cost=transformer_cost,
                cost_ratio=cost_ratio,
                roi=roi,
                breakeven=breakeven,
            )

            self.results.append(result)
            results.append(result.to_dict())

        return pd.DataFrame(results)

    def scan_multiple_metrics(
        self,
        data: pd.DataFrame,
        performance_classical: np.ndarray,
        performance_transformer: np.ndarray,
        complexity_columns: List[str],
        n_bins: int = 5,
    ) -> pd.DataFrame:
        """
        Scan thresholds across multiple complexity metrics.

        Args:
            data: DataFrame with complexity metrics
            performance_classical: Classical method performance per sample
            performance_transformer: Transformer performance per sample
            complexity_columns: List of column names to scan
            n_bins: Number of bins

        Returns:
            DataFrame with all results
        """
        all_results = []

        for col in complexity_columns:
            if col not in data.columns:
                print(f"Warning: Column {col} not found")
                continue

            print(f"Scanning threshold for: {col}")
            df = self.scan_threshold(
                data[col].values,
                performance_classical,
                performance_transformer,
                complexity_metric=col,
                n_bins=n_bins,
            )
            all_results.append(df)

        return pd.concat(all_results, ignore_index=True)

    def find_optimal_threshold(
        self,
        complexity_metric: str,
    ) -> Optional[Tuple[float, float]]:
        """
        Find the optimal complexity threshold for a metric.

        Returns the bin where:
        1. Performance delta is maximized
        2. ROI is positive

        Args:
            complexity_metric: Name of the complexity metric

        Returns:
            Tuple of (threshold_value, performance_delta) or None
        """
        metric_results = [
            r
            for r in self.results
            if r.complexity_metric == complexity_metric and r.breakeven
        ]

        if not metric_results:
            return None

        # Find bin with highest delta that's still ROI-positive
        best = max(metric_results, key=lambda r: r.performance_delta)
        threshold = best.bin_range[0]  # Lower bound of best bin

        return (threshold, best.performance_delta)

    def get_summary(self) -> pd.DataFrame:
        """Get summary of all scanned thresholds."""
        return pd.DataFrame([r.to_dict() for r in self.results])

    def get_breakeven_summary(self) -> pd.DataFrame:
        """Get only bins where Transformer is justified."""
        df = self.get_summary()
        return df[df["breakeven"] == True]


def analyze_140_word_boundary(
    word_counts: np.ndarray,
    classical_scores: np.ndarray,
    transformer_scores: np.ndarray,
    thresholds: List[int] = [70, 100, 140, 200, 300],
) -> pd.DataFrame:
    """
    Specifically test the "140-word boundary" hypothesis from doc.md.

    Args:
        word_counts: Word counts per sample
        classical_scores: Classical method performance
        transformer_scores: Transformer performance
        thresholds: Word count thresholds to test

    Returns:
        DataFrame with performance comparison at each threshold
    """
    results = []

    for threshold in thresholds:
        below_mask = word_counts < threshold
        above_mask = word_counts >= threshold

        if below_mask.sum() < 10 or above_mask.sum() < 10:
            continue

        # Below threshold
        classical_below = classical_scores[below_mask].mean()
        transformer_below = transformer_scores[below_mask].mean()
        delta_below = transformer_below - classical_below

        # Above threshold
        classical_above = classical_scores[above_mask].mean()
        transformer_above = transformer_scores[above_mask].mean()
        delta_above = transformer_above - classical_above

        results.append(
            {
                "threshold": threshold,
                "below_n": below_mask.sum(),
                "above_n": above_mask.sum(),
                "classical_below": classical_below,
                "transformer_below": transformer_below,
                "delta_below": delta_below,
                "classical_above": classical_above,
                "transformer_above": transformer_above,
                "delta_above": delta_above,
                "delta_improvement": delta_above
                - delta_below,  # How much better is transformer above threshold
            }
        )

    df = pd.DataFrame(results)

    # Find best threshold (where delta_improvement is maximized)
    if len(df) > 0:
        best_idx = df["delta_improvement"].idxmax()
        best_threshold = df.loc[best_idx, "threshold"]
        print(f"\nOptimal word count threshold: {best_threshold}")
        print(
            f"Delta improvement at threshold: {df.loc[best_idx, 'delta_improvement']:.4f}"
        )

    return df


if __name__ == "__main__":
    # Test with synthetic data
    np.random.seed(42)
    n = 1000

    # Simulate complexity scores
    complexity = np.random.exponential(50, n)  # Word counts

    # Simulate performance: Transformer better at high complexity
    noise = np.random.randn(n) * 0.1
    classical = 0.6 + noise - 0.001 * complexity  # Degrades with complexity
    transformer = 0.6 + noise + 0.001 * complexity  # Improves with complexity

    # Clip to valid range
    classical = np.clip(classical, 0, 1)
    transformer = np.clip(transformer, 0, 1)

    print("Testing Threshold Scanner")
    print("=" * 60)

    scanner = ThresholdScanner()
    results = scanner.scan_threshold(
        complexity,
        classical,
        transformer,
        complexity_metric="word_count",
        n_bins=5,
    )

    print("\nResults by complexity bin:")
    print(results.to_string(index=False))

    print("\n140-word boundary analysis:")
    boundary = analyze_140_word_boundary(complexity, classical, transformer)
    print(boundary.to_string(index=False))
