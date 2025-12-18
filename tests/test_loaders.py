"""
Unit tests for data loaders.

Verifies each loader returns a DataFrame with required columns:
['text', 'target', 'domain'] and optionally 'timestamp'.
"""

import pytest
import pandas as pd
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.loader import (
    DataLoaderFactory,
    FinanceLoader,
    TwitterFinanceLoader,
    CryptoLoader,
    RealEstateLoader,
    AirbnbSummariesLoader,
    BaselineLoader,
)


# Required columns for all datasets
REQUIRED_COLUMNS = ["text", "target", "domain"]


class TestDataLoaderFactory:
    """Tests for the DataLoaderFactory."""

    def test_list_datasets(self):
        """Test that list_datasets returns expected datasets."""
        datasets = DataLoaderFactory.list_datasets()
        assert isinstance(datasets, list)
        assert len(datasets) > 0
        assert "financial_phrasebank" in datasets
        assert "bitcoin_tweets" in datasets
        assert "airbnb_nyc" in datasets

    def test_get_loader_valid(self):
        """Test getting a valid loader."""
        loader = DataLoaderFactory.get_loader("financial_phrasebank")
        assert loader is not None

    def test_get_loader_invalid(self):
        """Test that invalid dataset name raises ValueError."""
        with pytest.raises(ValueError):
            DataLoaderFactory.get_loader("nonexistent_dataset")


class TestFinanceLoader:
    """Tests for FinanceLoader."""

    @pytest.fixture
    def loader(self):
        return FinanceLoader()

    def test_load_returns_dataframe(self, loader):
        """Test that load returns a pandas DataFrame."""
        df = loader.get_data()
        assert isinstance(df, pd.DataFrame)

    def test_required_columns_present(self, loader):
        """Test that required columns are present."""
        df = loader.get_data()
        for col in REQUIRED_COLUMNS:
            assert col in df.columns, f"Missing required column: {col}"

    def test_text_column_not_empty(self, loader):
        """Test that text column contains non-empty strings."""
        df = loader.get_data()
        assert df["text"].notna().all()
        assert (df["text"].str.len() > 0).all()

    def test_target_is_numeric(self, loader):
        """Test that target column is numeric (0, 1, 2)."""
        df = loader.get_data()
        assert df["target"].dtype in [int, "int64", "int32", float, "float64"]

    def test_domain_is_finance(self, loader):
        """Test that domain is 'finance'."""
        df = loader.get_data()
        assert (df["domain"] == "finance").all()


class TestCryptoLoader:
    """Tests for CryptoLoader."""

    @pytest.fixture
    def loader(self):
        return CryptoLoader()

    def test_load_returns_dataframe(self, loader):
        """Test that load returns a pandas DataFrame."""
        df = loader.get_data()
        assert isinstance(df, pd.DataFrame)

    def test_required_columns_present(self, loader):
        """Test that required columns are present."""
        df = loader.get_data()
        for col in REQUIRED_COLUMNS:
            assert col in df.columns, f"Missing required column: {col}"

    def test_has_timestamp(self, loader):
        """Test that timestamp column exists (optional)."""
        df = loader.get_data()
        # Timestamp is optional but should exist for crypto
        if "timestamp" in df.columns:
            assert df["timestamp"].notna().any()

    def test_domain_is_crypto(self, loader):
        """Test that domain is 'crypto'."""
        df = loader.get_data()
        assert (df["domain"] == "crypto").all()


class TestRealEstateLoader:
    """Tests for RealEstateLoader."""

    @pytest.fixture
    def loader(self):
        return RealEstateLoader()

    def test_load_returns_dataframe(self, loader):
        """Test that load returns a pandas DataFrame."""
        df = loader.get_data()
        assert isinstance(df, pd.DataFrame)

    def test_required_columns_present(self, loader):
        """Test that required columns are present."""
        df = loader.get_data()
        for col in REQUIRED_COLUMNS:
            assert col in df.columns, f"Missing required column: {col}"

    def test_target_is_log_transformed(self, loader):
        """Test that price target is log-transformed (reasonable range)."""
        df = loader.get_data()
        # Log prices should be in reasonable range (0-15 for most prices)
        assert df["target"].min() >= 0
        assert df["target"].max() < 20

    def test_domain_is_real_estate(self, loader):
        """Test that domain is 'real_estate'."""
        df = loader.get_data()
        assert (df["domain"] == "real_estate").all()


class TestBaselineLoader:
    """Tests for BaselineLoader (AG News, IMDB)."""

    @pytest.mark.parametrize("dataset_name", ["ag_news", "imdb"])
    def test_load_returns_dataframe(self, dataset_name):
        """Test that load returns a pandas DataFrame."""
        loader = BaselineLoader(dataset_name)
        df = loader.get_data()
        assert isinstance(df, pd.DataFrame)

    @pytest.mark.parametrize("dataset_name", ["ag_news", "imdb"])
    def test_required_columns_present(self, dataset_name):
        """Test that required columns are present."""
        loader = BaselineLoader(dataset_name)
        df = loader.get_data()
        for col in REQUIRED_COLUMNS:
            assert col in df.columns, f"Missing required column: {col}"


class TestAllLoaders:
    """Integration tests for all loaders."""

    @pytest.mark.parametrize(
        "dataset_name",
        DataLoaderFactory.list_datasets()
    )
    def test_all_loaders_have_required_columns(self, dataset_name):
        """Test that all loaders produce DataFrames with required columns."""
        loader = DataLoaderFactory.get_loader(dataset_name)
        df = loader.get_data()

        assert isinstance(df, pd.DataFrame), f"{dataset_name}: Not a DataFrame"

        for col in REQUIRED_COLUMNS:
            assert col in df.columns, f"{dataset_name}: Missing column '{col}'"

        # Text should be non-empty strings
        assert df["text"].notna().all(), f"{dataset_name}: Contains null text"

        # Target should not be null
        assert df["target"].notna().all(), f"{dataset_name}: Contains null target"

    @pytest.mark.parametrize(
        "dataset_name",
        DataLoaderFactory.list_datasets()
    )
    def test_all_loaders_have_data(self, dataset_name):
        """Test that all loaders return non-empty DataFrames."""
        loader = DataLoaderFactory.get_loader(dataset_name)
        df = loader.get_data()
        assert len(df) > 0, f"{dataset_name}: Empty DataFrame"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])



