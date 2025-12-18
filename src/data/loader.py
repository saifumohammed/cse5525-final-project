"""
Data Loading Pipeline for Semantic Mediators Research

Unified interface for loading datasets from different domains:
- Finance: Financial PhraseBank, Twitter Financial Sentiment
- Crypto: Bitcoin Tweets
- Real Estate: Airbnb NYC
- Baselines: AG News, IMDB
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Dict, Any
import pandas as pd
import numpy as np

try:
    from datasets import load_from_disk, load_dataset
    HAS_DATASETS = True
except ImportError:
    HAS_DATASETS = False
    load_from_disk = None
    load_dataset = None


PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"


class BaseDataLoader(ABC):
    """Abstract base class for dataset loaders."""
    
    def __init__(self, name: str, domain: str):
        self.name = name
        self.domain = domain
        self.data_path = DATA_DIR / domain / name
    
    @abstractmethod
    def load_raw(self) -> Any:
        """Load raw dataset from disk or Hugging Face."""
        pass
    
    @abstractmethod
    def process(self, raw_data: Any) -> pd.DataFrame:
        """Process raw data into standardized DataFrame with 'text' and 'target' columns."""
        pass
    
    def get_data(self) -> pd.DataFrame:
        """Load and process dataset."""
        raw = self.load_raw()
        return self.process(raw)


class FinancialPhraseBankLoader(BaseDataLoader):
    """Loader for Financial PhraseBank dataset."""
    
    def __init__(self):
        super().__init__("financial_phrasebank", "finance")
    
    def load_raw(self) -> Any:
        if self.data_path.exists():
            return load_from_disk(str(self.data_path))
        return load_dataset("nickmuchi/financial-classification")
    
    def process(self, raw_data: Any) -> pd.DataFrame:
        if hasattr(raw_data, "keys"):
            split = "train" if "train" in raw_data.keys() else list(raw_data.keys())[0]
            df = raw_data[split].to_pandas()
        else:
            df = raw_data.to_pandas()
        
        # Standardize column names
        text_col = None
        for col in ["text", "sentence", "content"]:
            if col in df.columns:
                text_col = col
                break
        
        target_col = None
        for col in ["label", "labels", "sentiment", "target"]:
            if col in df.columns:
                target_col = col
                break
        
        if text_col is None or target_col is None:
            raise ValueError(f"Could not find text/target columns in {df.columns.tolist()}")
        
        result = pd.DataFrame({
            "text": df[text_col].astype(str),
            "target": df[target_col],
        })
        
        # Convert string labels to numeric if needed
        if result["target"].dtype == object:
            label_map = {label: i for i, label in enumerate(result["target"].unique())}
            result["target"] = result["target"].map(label_map)
        
        return result.dropna()


class TwitterFinancialSentimentLoader(BaseDataLoader):
    """Loader for Twitter Financial News Sentiment dataset."""
    
    def __init__(self):
        super().__init__("twitter_financial_sentiment", "finance")
    
    def load_raw(self) -> Any:
        if self.data_path.exists():
            return load_from_disk(str(self.data_path))
        return load_dataset("zeroshot/twitter-financial-news-sentiment")
    
    def process(self, raw_data: Any) -> pd.DataFrame:
        if hasattr(raw_data, "keys"):
            split = "train" if "train" in raw_data.keys() else list(raw_data.keys())[0]
            df = raw_data[split].to_pandas()
        else:
            df = raw_data.to_pandas()
        
        text_col = "text" if "text" in df.columns else df.columns[0]
        target_col = "label" if "label" in df.columns else df.columns[-1]
        
        result = pd.DataFrame({
            "text": df[text_col].astype(str),
            "target": df[target_col],
        })
        
        if result["target"].dtype == object:
            label_map = {label: i for i, label in enumerate(result["target"].unique())}
            result["target"] = result["target"].map(label_map)
        
        return result.dropna()


class BitcoinTweetsLoader(BaseDataLoader):
    """Loader for Bitcoin Tweets Sentiment dataset."""
    
    def __init__(self):
        super().__init__("bitcoin_tweets", "crypto")
    
    def load_raw(self) -> Any:
        if self.data_path.exists():
            return load_from_disk(str(self.data_path))
        return load_dataset("ckandemir/bitcoin_tweets_sentiment_kaggle")
    
    def process(self, raw_data: Any) -> pd.DataFrame:
        if hasattr(raw_data, "keys"):
            split = "train" if "train" in raw_data.keys() else list(raw_data.keys())[0]
            df = raw_data[split].to_pandas()
        else:
            df = raw_data.to_pandas()
        
        # Find text column
        text_col = None
        for col in ["text", "tweet", "content", "clean_text"]:
            if col in df.columns:
                text_col = col
                break
        if text_col is None:
            text_col = df.columns[0]
        
        # Find target column
        target_col = None
        for col in ["sentiment", "label", "target"]:
            if col in df.columns:
                target_col = col
                break
        if target_col is None:
            target_col = df.columns[-1]
        
        result = pd.DataFrame({
            "text": df[text_col].astype(str),
            "target": df[target_col],
        })
        
        if result["target"].dtype == object:
            label_map = {label: i for i, label in enumerate(result["target"].unique())}
            result["target"] = result["target"].map(label_map)
        
        return result.dropna()


class AirbnbNYCLoader(BaseDataLoader):
    """Loader for Airbnb NYC listings dataset."""
    
    def __init__(self):
        super().__init__("airbnb_nyc", "real_estate")
    
    def load_raw(self) -> Any:
        if self.data_path.exists():
            return load_from_disk(str(self.data_path))
        return load_dataset("gradio/NYC-Airbnb-Open-Data")
    
    def process(self, raw_data: Any) -> pd.DataFrame:
        if hasattr(raw_data, "keys"):
            split = "train" if "train" in raw_data.keys() else list(raw_data.keys())[0]
            df = raw_data[split].to_pandas()
        else:
            df = raw_data.to_pandas()
        
        # Combine name and other text fields
        text_parts = []
        for col in ["name", "neighbourhood", "neighbourhood_group", "room_type"]:
            if col in df.columns:
                text_parts.append(df[col].astype(str))
        
        if text_parts:
            combined_text = text_parts[0]
            for part in text_parts[1:]:
                combined_text = combined_text + " " + part
        else:
            combined_text = df.iloc[:, 0].astype(str)
        
        # Use price as target (regression)
        price_col = "price" if "price" in df.columns else None
        if price_col is None:
            for col in df.columns:
                if "price" in col.lower():
                    price_col = col
                    break
        
        if price_col is None:
            raise ValueError(f"Could not find price column in {df.columns.tolist()}")
        
        # Clean price column
        prices = df[price_col]
        if prices.dtype == object:
            prices = prices.str.replace(r"[$,]", "", regex=True).astype(float)
        
        result = pd.DataFrame({
            "text": combined_text,
            "target": prices,
        })
        
        # Remove outliers (prices > 99th percentile or <= 0)
        q99 = result["target"].quantile(0.99)
        result = result[(result["target"] > 0) & (result["target"] <= q99)]
        
        # Log transform for regression
        result["target"] = np.log1p(result["target"])
        
        return result.dropna()


class AGNewsLoader(BaseDataLoader):
    """Loader for AG News topic classification dataset."""
    
    def __init__(self):
        super().__init__("ag_news", "baselines")
    
    def load_raw(self) -> Any:
        if self.data_path.exists():
            return load_from_disk(str(self.data_path))
        return load_dataset("fancyzhx/ag_news")
    
    def process(self, raw_data: Any) -> pd.DataFrame:
        if hasattr(raw_data, "keys"):
            split = "train" if "train" in raw_data.keys() else list(raw_data.keys())[0]
            df = raw_data[split].to_pandas()
        else:
            df = raw_data.to_pandas()
        
        text_col = "text" if "text" in df.columns else df.columns[0]
        target_col = "label" if "label" in df.columns else df.columns[-1]
        
        return pd.DataFrame({
            "text": df[text_col].astype(str),
            "target": df[target_col],
        }).dropna()


class IMDBLoader(BaseDataLoader):
    """Loader for IMDB sentiment classification dataset."""
    
    def __init__(self):
        super().__init__("imdb", "baselines")
    
    def load_raw(self) -> Any:
        if self.data_path.exists():
            return load_from_disk(str(self.data_path))
        return load_dataset("stanfordnlp/imdb")
    
    def process(self, raw_data: Any) -> pd.DataFrame:
        if hasattr(raw_data, "keys"):
            split = "train" if "train" in raw_data.keys() else list(raw_data.keys())[0]
            df = raw_data[split].to_pandas()
        else:
            df = raw_data.to_pandas()
        
        text_col = "text" if "text" in df.columns else df.columns[0]
        target_col = "label" if "label" in df.columns else df.columns[-1]
        
        return pd.DataFrame({
            "text": df[text_col].astype(str),
            "target": df[target_col],
        }).dropna()


class DataLoaderFactory:
    """Factory for creating dataset loaders."""
    
    _loaders = {
        "financial_phrasebank": FinancialPhraseBankLoader,
        "twitter_financial_sentiment": TwitterFinancialSentimentLoader,
        "bitcoin_tweets": BitcoinTweetsLoader,
        "airbnb_nyc": AirbnbNYCLoader,
        "ag_news": AGNewsLoader,
        "imdb": IMDBLoader,
    }
    
    @classmethod
    def get_loader(cls, dataset_name: str) -> BaseDataLoader:
        """Get a loader instance for the specified dataset."""
        if dataset_name not in cls._loaders:
            available = list(cls._loaders.keys())
            raise ValueError(f"Unknown dataset: {dataset_name}. Available: {available}")
        return cls._loaders[dataset_name]()
    
    @classmethod
    def list_datasets(cls) -> list:
        """List all available datasets."""
        return list(cls._loaders.keys())


if __name__ == "__main__":
    # Test loaders
    print("Testing DataLoaderFactory")
    print("=" * 60)
    
    for name in DataLoaderFactory.list_datasets():
        print(f"\nTesting: {name}")
        try:
            loader = DataLoaderFactory.get_loader(name)
            df = loader.get_data()
            print(f"  Loaded {len(df)} samples")
            print(f"  Columns: {df.columns.tolist()}")
            print(f"  Target dtype: {df['target'].dtype}")
            print(f"  Sample text: {df['text'].iloc[0][:60]}...")
        except Exception as e:
            print(f"  Error: {e}")

