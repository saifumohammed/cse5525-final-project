"""
TASK-3.5: Statistical Validity Tests

Tests for analysis modules:
1. Mock Mediation: Verify mediation calculation with known parameters
2. Split Integrity: Ensure TimeSeriesSplit respects temporal order
"""

import pytest
import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.analysis.mediation import calculate_mediation, MediationResult
from src.analysis.thresholds import (
    ThresholdScanner,
    create_complexity_bins,
    calculate_roi,
    analyze_140_word_boundary,
)
from src.models.trainer import ModelTrainer


class TestMediationAnalysis:
    """Tests for causal mediation analysis."""

    def test_synthetic_mediation_50_percent(self):
        """
        Test with synthetic data where M fully mediates X -> Y.
        
        Setup:
            X ~ N(0, 1)
            M = 0.5 * X + noise  (path a)
            Y = 0.5 * M + noise  (path b, no direct c')
            
        Expected (after standardization):
            - High percent mediation (>80%) since there's no direct effect
            - Significant indirect effect (Sobel p < 0.05)
            - Direct effect c' should be near 0
        """
        np.random.seed(42)
        n = 1000
        
        X = np.random.randn(n)
        noise_m = np.random.randn(n) * 0.3
        noise_y = np.random.randn(n) * 0.3
        
        # M = 0.5 * X + noise (path a)
        M = 0.5 * X + noise_m
        
        # Y = 0.5 * M + noise (no direct X -> Y effect)
        Y = 0.5 * M + noise_y
        
        result = calculate_mediation(X, M, Y, mediator_name="test_M", bootstrap_samples=100)
        
        # Check that mediation is detected
        assert isinstance(result, MediationResult)
        
        # Since there's no direct effect, mediation should be high (>80%)
        assert result.percent_mediated > 80, f"percent_mediated={result.percent_mediated}, expected >80%"
        
        # Direct effect (c') should be near zero
        assert abs(result.path_c_prime) < 0.15, f"path_c_prime={result.path_c_prime}, expected ~0"
        
        # Indirect effect should be significant
        assert result.sobel_pvalue < 0.05, f"sobel_pvalue={result.sobel_pvalue}, expected <0.05"

    def test_synthetic_mediation_partial(self):
        """
        Test partial mediation where both direct and indirect effects exist.
        
        Setup:
            X ~ N(0, 1)
            M = 0.5 * X + noise  (path a)
            Y = 0.3 * X + 0.4 * M + noise  (path c' and path b)
            
        Expected (after standardization):
            - Percent mediated around 30-50%
            - Both direct and indirect effects significant
            - All paths (a, b, c') should be non-zero
        """
        np.random.seed(42)
        n = 1000
        
        X = np.random.randn(n)
        M = 0.5 * X + np.random.randn(n) * 0.3
        Y = 0.3 * X + 0.4 * M + np.random.randn(n) * 0.3
        
        result = calculate_mediation(X, M, Y, mediator_name="test_M", bootstrap_samples=100)
        
        # Percent mediated should be around 30-50% (partial mediation)
        assert 25 < result.percent_mediated < 55, f"percent_mediated={result.percent_mediated}"
        
        # All paths should be significant (non-zero)
        assert abs(result.path_a) > 0.3, f"path_a={result.path_a}, expected significant"
        assert abs(result.path_b) > 0.2, f"path_b={result.path_b}, expected significant"
        assert abs(result.path_c_prime) > 0.3, f"path_c_prime={result.path_c_prime}, expected significant"
        
        # Indirect effect should be significant
        assert result.sobel_pvalue < 0.05, f"sobel_pvalue={result.sobel_pvalue}"

    def test_no_mediation(self):
        """Test when M doesn't mediate (M is independent of X)."""
        np.random.seed(42)
        n = 500
        
        X = np.random.randn(n)
        M = np.random.randn(n)  # Independent of X
        Y = 0.5 * X + np.random.randn(n) * 0.3
        
        result = calculate_mediation(X, M, Y, mediator_name="test_M", bootstrap_samples=100)
        
        # Path a should be near 0 (no X -> M relationship)
        assert abs(result.path_a) < 0.15, f"path_a={result.path_a}, expected ~0"
        
        # Percent mediated should be low
        assert abs(result.percent_mediated) < 20, f"percent_mediated={result.percent_mediated}"

    def test_mediation_with_high_dim_embedding(self):
        """Test that high-dimensional X is properly reduced."""
        np.random.seed(42)
        n = 500
        
        # High-dimensional embedding
        X = np.random.randn(n, 768)  # BERT-like embedding
        
        # Create M and Y based on first component
        M = 0.5 * X[:, 0] + np.random.randn(n) * 0.3
        Y = 0.3 * X[:, 0] + 0.4 * M + np.random.randn(n) * 0.3
        
        result = calculate_mediation(X, M, Y, mediator_name="test_M", bootstrap_samples=50)
        
        # Should still detect mediation
        assert isinstance(result, MediationResult)
        assert result.n_samples == n


class TestThresholdScanner:
    """Tests for threshold scanner."""

    def test_create_bins_quantile(self):
        """Test quantile binning creates equal-sized bins."""
        np.random.seed(42)
        scores = np.random.randn(300)
        
        bin_labels, bin_info = create_complexity_bins(scores, n_bins=3)
        
        # Should have 3 unique labels
        assert len(set(bin_labels)) == 3
        
        # Each bin should have roughly equal samples
        for label in set(bin_labels):
            count = (bin_labels == label).sum()
            assert 80 < count < 120, f"Bin {label} has {count} samples"

    def test_calculate_roi_positive(self):
        """Test ROI calculation with positive delta."""
        delta = 0.1  # 10% improvement
        cost_ratio = 100  # 100x more expensive
        baseline = 0.5
        
        roi = calculate_roi(delta, cost_ratio, baseline)
        
        # ROI should be positive but small (due to high cost)
        assert roi > 0
        assert roi < 1  # Should be penalized by cost

    def test_calculate_roi_negative(self):
        """Test ROI calculation with negative delta."""
        delta = -0.05  # 5% worse
        cost_ratio = 100
        baseline = 0.5
        
        roi = calculate_roi(delta, cost_ratio, baseline)
        
        # ROI should be negative
        assert roi < 0

    def test_threshold_scanner_finds_crossover(self):
        """Test that scanner identifies crossover point."""
        np.random.seed(42)
        n = 500
        
        # Complexity scores
        complexity = np.linspace(0, 200, n)
        
        # Classical degrades with complexity
        classical = 0.7 - 0.001 * complexity + np.random.randn(n) * 0.02
        
        # Transformer improves with complexity
        transformer = 0.5 + 0.001 * complexity + np.random.randn(n) * 0.02
        
        scanner = ThresholdScanner()
        results = scanner.scan_threshold(
            complexity, classical, transformer,
            complexity_metric="test_complexity",
            n_bins=5,
        )
        
        # Should have results for each bin
        assert len(results) >= 3
        
        # Low bins should favor classical, high bins should favor transformer
        low_delta = results[results["bin_label"] == "Low"]["performance_delta"].values
        high_delta = results[results["bin_label"] == "High"]["performance_delta"].values
        
        if len(low_delta) > 0 and len(high_delta) > 0:
            assert high_delta[0] > low_delta[0], "Transformer should improve more at high complexity"

    def test_140_word_boundary_analysis(self):
        """Test 140-word boundary analysis."""
        np.random.seed(42)
        n = 500
        
        word_counts = np.random.exponential(100, n)
        classical = 0.6 + np.random.randn(n) * 0.05
        transformer = 0.6 + 0.001 * word_counts + np.random.randn(n) * 0.05
        
        results = analyze_140_word_boundary(
            word_counts, classical, transformer,
            thresholds=[70, 100, 140, 200],
        )
        
        assert len(results) >= 3
        assert "threshold" in results.columns
        assert "delta_improvement" in results.columns


class TestModelTrainerSplit:
    """Tests for ModelTrainer splitting strategies."""

    def test_timeseries_split_respects_order(self):
        """Ensure TimeSeriesSplit train indices < test indices."""
        from sklearn.model_selection import TimeSeriesSplit
        
        n = 100
        X = np.random.randn(n, 10)
        
        splitter = TimeSeriesSplit(n_splits=5)
        
        for train_idx, test_idx in splitter.split(X):
            # All train indices should be less than all test indices
            assert train_idx.max() < test_idx.min(), \
                "TimeSeriesSplit should respect temporal order"

    def test_trainer_uses_correct_splitter_for_domain(self):
        """Test that trainer selects TimeSeriesSplit for time-series domains."""
        trainer = ModelTrainer()
        
        # Crypto/Finance should use TimeSeriesSplit
        crypto_splitter = trainer._get_splitter("crypto")
        assert "TimeSeriesSplit" in str(type(crypto_splitter))
        
        finance_splitter = trainer._get_splitter("finance")
        assert "TimeSeriesSplit" in str(type(finance_splitter))
        
        # Baselines should use KFold
        baseline_splitter = trainer._get_splitter("baseline_ag_news")
        assert "KFold" in str(type(baseline_splitter))

    def test_trainer_produces_valid_results(self):
        """Test that trainer produces valid results structure."""
        np.random.seed(42)
        n = 200
        X = np.random.randn(n, 100)
        Y = X[:, 0] * 2 + np.random.randn(n) * 0.5
        
        trainer = ModelTrainer(n_splits=3)
        result = trainer.train_and_evaluate(
            X, Y, "test_domain", "test_embedding"
        )
        
        assert result.domain == "test_domain"
        assert result.embedding_type == "test_embedding"
        assert result.task_type == "regression"
        assert result.rmse > 0
        assert -1 <= result.r2 <= 1

    def test_trainer_complexity_bins(self):
        """Test training with complexity bins."""
        np.random.seed(42)
        n = 300
        X = np.random.randn(n, 50)
        Y = X[:, 0] + np.random.randn(n) * 0.3
        complexity = np.random.randn(n)
        
        trainer = ModelTrainer(n_splits=3)
        results = trainer.compare_by_complexity_bins(
            X, Y, complexity,
            domain="test",
            embedding_type="test_emb",
            n_bins=3,
        )
        
        # Should have results for each bin
        assert len(results) >= 2
        assert "complexity_bin" in results.columns


class TestIntegration:
    """Integration tests combining multiple modules."""

    def test_full_analysis_pipeline(self):
        """Test a simplified full analysis pipeline."""
        np.random.seed(42)
        n = 200
        
        # Simulate data
        embeddings = np.random.randn(n, 100)
        targets = embeddings[:, 0] * 2 + np.random.randn(n) * 0.5
        entity_density = 0.3 * embeddings[:, 0] + np.random.randn(n) * 0.2
        word_count = np.abs(np.random.randn(n) * 50 + 100)
        
        # 1. Train model
        trainer = ModelTrainer(n_splits=3)
        train_result = trainer.train_and_evaluate(
            embeddings, targets, "test", "test_emb"
        )
        assert train_result.r2 > 0
        
        # 2. Mediation analysis
        med_result = calculate_mediation(
            embeddings, entity_density, targets,
            mediator_name="entity_density",
            bootstrap_samples=50,
        )
        assert isinstance(med_result, MediationResult)
        
        # 3. Threshold analysis
        scanner = ThresholdScanner()
        classical_perf = np.random.rand(n) * 0.3 + 0.4
        transformer_perf = np.random.rand(n) * 0.3 + 0.5
        
        thresh_results = scanner.scan_threshold(
            word_count, classical_perf, transformer_perf,
            complexity_metric="word_count",
            n_bins=3,
        )
        assert len(thresh_results) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

