"""
TASK-3.2: Causal Mediation Analysis Engine

Implements Baron-Kenny mediation analysis to test whether semantic properties
(Entity Density, Lexical Diversity, Sentiment Intensity) mediate the
relationship between text embeddings and prediction outcomes.

The core question: Do embeddings predict outcomes BECAUSE they capture
semantic properties, or through other mechanisms?

Mathematical Framework:
    X = Embedding (predictor)
    M = Mediator (semantic property like entity_density)
    Y = Outcome (price, sentiment, etc.)

    Path c  (Total Effect):    Y ~ X
    Path a:                    M ~ X
    Path b & c' (Direct):      Y ~ X + M

    Indirect Effect = a * b
    Percent Mediated = (a * b) / c
"""

from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import stats

try:
    import statsmodels.api as sm

    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False


@dataclass
class MediationResult:
    """Container for mediation analysis results."""

    # Path coefficients
    path_c: float  # Total effect (X -> Y)
    path_a: float  # X -> M
    path_b: float  # M -> Y (controlling for X)
    path_c_prime: float  # Direct effect (X -> Y controlling for M)

    # Effects
    indirect_effect: float  # a * b
    direct_effect: float  # c'
    total_effect: float  # c
    percent_mediated: float  # (a * b) / c * 100

    # Statistical significance
    path_c_pvalue: float = 0.0
    path_a_pvalue: float = 0.0
    path_b_pvalue: float = 0.0
    path_c_prime_pvalue: float = 0.0
    sobel_z: float = 0.0
    sobel_pvalue: float = 0.0

    # Standard errors (for bootstrap)
    path_a_se: float = 0.0
    path_b_se: float = 0.0
    indirect_effect_se: float = 0.0

    # Bootstrap CI (if computed)
    indirect_ci_lower: float = 0.0
    indirect_ci_upper: float = 0.0

    # Metadata
    mediator_name: str = ""
    n_samples: int = 0
    r2_total: float = 0.0
    r2_mediated: float = 0.0

    def to_dict(self) -> Dict:
        return {
            "mediator": self.mediator_name,
            "path_c_total": self.path_c,
            "path_a": self.path_a,
            "path_b": self.path_b,
            "path_c_prime_direct": self.path_c_prime,
            "indirect_effect": self.indirect_effect,
            "percent_mediated": self.percent_mediated,
            "sobel_z": self.sobel_z,
            "sobel_pvalue": self.sobel_pvalue,
            "indirect_ci_lower": self.indirect_ci_lower,
            "indirect_ci_upper": self.indirect_ci_upper,
            "r2_total": self.r2_total,
            "r2_mediated": self.r2_mediated,
            "n_samples": self.n_samples,
            "significant": self.sobel_pvalue < 0.05,
        }

    def __str__(self) -> str:
        sig = "*" if self.sobel_pvalue < 0.05 else ""
        return (
            f"Mediation Analysis ({self.mediator_name}):\n"
            f"  Total Effect (c):    {self.path_c:.4f}\n"
            f"  Direct Effect (c'):  {self.path_c_prime:.4f}\n"
            f"  Indirect Effect:     {self.indirect_effect:.4f}{sig}\n"
            f"  Percent Mediated:    {self.percent_mediated:.1f}%\n"
            f"  Sobel Z:             {self.sobel_z:.3f} (p={self.sobel_pvalue:.4f})\n"
            f"  95% CI:              [{self.indirect_ci_lower:.4f}, {self.indirect_ci_upper:.4f}]"
        )


def _reduce_embedding_dim(X: np.ndarray, method: str = "pca") -> np.ndarray:
    """
    Reduce high-dimensional embeddings to 1D for mediation analysis.

    For mediation analysis, we need a scalar or low-dimensional X.
    Options:
    - PCA(n=1): First principal component
    - mean: Mean of all dimensions
    - prediction: Use model prediction as proxy (external)

    Args:
        X: Embedding matrix (n_samples, embedding_dim)
        method: Reduction method

    Returns:
        1D array (n_samples,)
    """
    if X.ndim == 1:
        return X

    if method == "pca":
        from sklearn.decomposition import PCA

        pca = PCA(n_components=1)
        return pca.fit_transform(X).ravel()
    elif method == "mean":
        return X.mean(axis=1)
    else:
        raise ValueError(f"Unknown reduction method: {method}")


def calculate_mediation(
    X: np.ndarray,
    M: np.ndarray,
    Y: np.ndarray,
    mediator_name: str = "mediator",
    reduce_method: str = "pca",
    bootstrap_samples: int = 1000,
) -> MediationResult:
    """
    Perform Baron-Kenny mediation analysis.

    Tests whether the mediator M explains part of the relationship
    between X (embeddings) and Y (outcome).

    Args:
        X: Predictor (embeddings), will be reduced to 1D if high-dimensional
        M: Mediator variable (1D, e.g., entity_density)
        Y: Outcome variable (1D, e.g., price)
        mediator_name: Name for reporting
        reduce_method: How to reduce X if high-dimensional
        bootstrap_samples: Number of bootstrap samples for CI

    Returns:
        MediationResult with all coefficients and statistics
    """
    if not HAS_STATSMODELS:
        raise ImportError("statsmodels is required for mediation analysis")

    # Reduce X if high-dimensional
    if X.ndim == 2 and X.shape[1] > 1:
        X = _reduce_embedding_dim(X, method=reduce_method)

    # Ensure 1D arrays
    X = np.asarray(X).ravel()
    M = np.asarray(M).ravel()
    Y = np.asarray(Y).ravel()

    # Remove any NaN
    valid = ~(np.isnan(X) | np.isnan(M) | np.isnan(Y))
    X, M, Y = X[valid], M[valid], Y[valid]
    n = len(Y)

    # Standardize for comparable coefficients
    X = (X - X.mean()) / X.std()
    M = (M - M.mean()) / M.std()
    Y = (Y - Y.mean()) / Y.std()

    # Add constant for OLS
    X_const = sm.add_constant(X)

    # Step 1: Path c (Total Effect) - Y ~ X
    model_c = sm.OLS(Y, X_const).fit()
    path_c = model_c.params[1]
    path_c_pvalue = model_c.pvalues[1]
    r2_total = model_c.rsquared

    # Step 2: Path a - M ~ X
    model_a = sm.OLS(M, X_const).fit()
    path_a = model_a.params[1]
    path_a_pvalue = model_a.pvalues[1]
    path_a_se = model_a.bse[1]

    # Step 3: Paths b and c' - Y ~ X + M
    XM = np.column_stack([np.ones(n), X, M])
    model_bc = sm.OLS(Y, XM).fit()
    path_c_prime = model_bc.params[1]  # Direct effect
    path_b = model_bc.params[2]  # M -> Y controlling for X
    path_c_prime_pvalue = model_bc.pvalues[1]
    path_b_pvalue = model_bc.pvalues[2]
    path_b_se = model_bc.bse[2]
    r2_mediated = model_bc.rsquared

    # Calculate indirect effect
    indirect_effect = path_a * path_b

    # Percent mediated (only meaningful if c != 0)
    if abs(path_c) > 1e-10:
        percent_mediated = (indirect_effect / path_c) * 100
    else:
        percent_mediated = 0.0

    # Sobel test for significance of indirect effect
    sobel_se = np.sqrt(path_a**2 * path_b_se**2 + path_b**2 * path_a_se**2)
    sobel_z = indirect_effect / sobel_se if sobel_se > 0 else 0
    sobel_pvalue = 2 * (1 - stats.norm.cdf(abs(sobel_z)))

    # Bootstrap confidence interval for indirect effect
    bootstrap_indirect = []
    for _ in range(bootstrap_samples):
        idx = np.random.choice(n, n, replace=True)
        X_b, M_b, Y_b = X[idx], M[idx], Y[idx]

        try:
            X_const_b = sm.add_constant(X_b)
            a_b = sm.OLS(M_b, X_const_b).fit().params[1]

            XM_b = np.column_stack([np.ones(len(X_b)), X_b, M_b])
            b_b = sm.OLS(Y_b, XM_b).fit().params[2]

            bootstrap_indirect.append(a_b * b_b)
        except Exception:
            continue

    if bootstrap_indirect:
        ci_lower = np.percentile(bootstrap_indirect, 2.5)
        ci_upper = np.percentile(bootstrap_indirect, 97.5)
        indirect_se = np.std(bootstrap_indirect)
    else:
        ci_lower, ci_upper, indirect_se = 0, 0, sobel_se

    return MediationResult(
        path_c=path_c,
        path_a=path_a,
        path_b=path_b,
        path_c_prime=path_c_prime,
        indirect_effect=indirect_effect,
        direct_effect=path_c_prime,
        total_effect=path_c,
        percent_mediated=percent_mediated,
        path_c_pvalue=path_c_pvalue,
        path_a_pvalue=path_a_pvalue,
        path_b_pvalue=path_b_pvalue,
        path_c_prime_pvalue=path_c_prime_pvalue,
        sobel_z=sobel_z,
        sobel_pvalue=sobel_pvalue,
        path_a_se=path_a_se,
        path_b_se=path_b_se,
        indirect_effect_se=indirect_se,
        indirect_ci_lower=ci_lower,
        indirect_ci_upper=ci_upper,
        mediator_name=mediator_name,
        n_samples=n,
        r2_total=r2_total,
        r2_mediated=r2_mediated,
    )


def analyze_multiple_mediators(
    X: np.ndarray,
    mediators: pd.DataFrame,
    Y: np.ndarray,
    reduce_method: str = "pca",
    bootstrap_samples: int = 1000,
) -> pd.DataFrame:
    """
    Test multiple potential mediators.

    Args:
        X: Predictor (embeddings)
        mediators: DataFrame where each column is a potential mediator
        Y: Outcome variable
        reduce_method: How to reduce X if high-dimensional
        bootstrap_samples: Number of bootstrap samples

    Returns:
        DataFrame with mediation results for each mediator
    """
    results = []

    for col in mediators.columns:
        print(f"Analyzing mediator: {col}...")
        M = mediators[col].values

        try:
            result = calculate_mediation(
                X,
                M,
                Y,
                mediator_name=col,
                reduce_method=reduce_method,
                bootstrap_samples=bootstrap_samples,
            )
            results.append(result.to_dict())
        except Exception as e:
            print(f"  Error: {e}")

    return pd.DataFrame(results)


def compare_embedding_mediation(
    embeddings_dict: Dict[str, np.ndarray],
    mediators: pd.DataFrame,
    Y: np.ndarray,
    bootstrap_samples: int = 500,
) -> pd.DataFrame:
    """
    Compare mediation effects across different embedding types.

    This addresses RQ1: Do different embeddings capture semantic
    properties differently?

    Args:
        embeddings_dict: Dict mapping embedding names to matrices
        mediators: DataFrame with mediator variables
        Y: Outcome variable
        bootstrap_samples: Number of bootstrap samples

    Returns:
        DataFrame comparing mediation across embeddings
    """
    all_results = []

    for emb_name, X in embeddings_dict.items():
        print(f"\nAnalyzing embedding: {emb_name}")
        print("-" * 40)

        for col in mediators.columns:
            M = mediators[col].values

            try:
                result = calculate_mediation(
                    X,
                    M,
                    Y,
                    mediator_name=col,
                    bootstrap_samples=bootstrap_samples,
                )
                result_dict = result.to_dict()
                result_dict["embedding"] = emb_name
                all_results.append(result_dict)

                sig = "*" if result.sobel_pvalue < 0.05 else ""
                print(f"  {col}: {result.percent_mediated:.1f}% mediated{sig}")

            except Exception as e:
                print(f"  {col}: Error - {e}")

    return pd.DataFrame(all_results)


if __name__ == "__main__":
    # Test with synthetic data
    np.random.seed(42)
    n = 500

    # Create synthetic data where M mediates X -> Y
    # X -> M (path a = 0.5)
    # M -> Y (path b = 0.4)
    # X -> Y direct (path c' = 0.3)

    X = np.random.randn(n)
    M = 0.5 * X + np.random.randn(n) * 0.5  # path a = 0.5
    Y = 0.3 * X + 0.4 * M + np.random.randn(n) * 0.5  # path c' = 0.3, path b = 0.4

    print("Testing Mediation Analysis with Synthetic Data")
    print("=" * 60)
    print("True parameters: a=0.5, b=0.4, c'=0.3")
    print("Expected: indirect = 0.2, total = 0.5, mediated = 40%")
    print("=" * 60)

    result = calculate_mediation(X, M, Y, mediator_name="synthetic_M")
    print(result)
