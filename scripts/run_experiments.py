"""
Experiment Orchestrator: Fog Index Complexity Threshold Analysis

Compares TF-IDF vs Transformer embeddings WITHIN each domain across
different Fog Index complexity levels to test the hypothesis:
"Transformers provide more benefit as text complexity increases"

For each domain:
1. Compute Fog Index for all texts
2. Bin texts into complexity quintiles (Q1-Q5) by Fog Index
3. Train models with each embedding type per bin
4. Compare performance: TF-IDF vs Transformers at each complexity level
"""

import sys
import gc
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import DataLoaderFactory
from src.models.trainer import ModelTrainer, TrainingResult
from src.models.embedder import EmbedderFactory, EMBEDDINGS_DIR
from src.features.complexity_metrics import add_metrics_to_dataframe

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)


EXPERIMENT_CONFIG = {
    "datasets": {
        "financial_phrasebank": {
            "task": "classification",
            "domain": "finance",
        },
        "bitcoin_tweets": {
            "task": "classification",
            "domain": "crypto",
        },
        "airbnb_nyc": {
            "task": "regression",
            "domain": "real_estate",
        },
        },
    "embeddings": {
        "classical": ["tfidf"],
        "transformer": ["sbert"],  # Using SBERT 
    },
    "fog_index_bins": 5,  
    "n_splits": 5,
    "random_state": 42,
}


class FogIndexExperiment:
    """
    Compares embedding methods across Fog Index complexity levels
    within a single domain.
    """
    
    def __init__(
        self,
        dataset_name: str,
        config: Dict = None,
        verbose: bool = True,
    ):
        self.dataset_name = dataset_name
        self.config = config or EXPERIMENT_CONFIG
        self.verbose = verbose
        
        dataset_config = self.config["datasets"].get(dataset_name)
        if not dataset_config:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        
        self.task = dataset_config["task"]
        self.domain = dataset_config["domain"]
        
        self.trainer = ModelTrainer(
            n_splits=self.config["n_splits"],
            random_state=self.config["random_state"],
        )
    
        self.df = None
        self.embeddings_cache = {}
        self.results = []
    
    def log(self, msg: str):
        if self.verbose:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")
    
    def load_data(self, sample_size: Optional[int] = None) -> pd.DataFrame:
        """Load dataset and compute complexity metrics."""
        self.log(f"Loading dataset: {self.dataset_name}")
        
        loader = DataLoaderFactory.get_loader(self.dataset_name)
        df = loader.get_data()
        
        if sample_size and len(df) > sample_size:
            df = df.sample(sample_size, random_state=42).reset_index(drop=True)
            self.log(f"Sampled to {len(df)} samples")
        else:
            self.log(f"Loaded {len(df)} samples")
        
        # Compute Fog Index and other complexity metrics
        if "fog_index" not in df.columns:
            self.log("Computing Fog Index and complexity metrics...")
            df = add_metrics_to_dataframe(
                df, text_column="text",
                include_entities=True,
                show_progress=self.verbose,
            )
        
        self.df = df
        return df
    
    def generate_embeddings(self, embedding_type: str) -> np.ndarray:
        """Generate or load cached embeddings."""
        if embedding_type in self.embeddings_cache:
            return self.embeddings_cache[embedding_type]
        
        cache_path = EMBEDDINGS_DIR / f"{self.dataset_name}_{embedding_type}_embeddings.npy"
        
        if cache_path.exists():
            self.log(f"Loading cached {embedding_type} embeddings...")
            embeddings = np.load(cache_path)
        else:
            self.log(f"Generating {embedding_type} embeddings...")
            embedder = EmbedderFactory.get_embedder(embedding_type)
            embeddings = embedder.generate(
                self.df["text"].tolist(),
                cache_key=self.dataset_name,
            )
        
        self.embeddings_cache[embedding_type] = embeddings
        self.log(f"Embeddings shape: {embeddings.shape}")
        return embeddings
    
    def create_fog_index_bins(self) -> pd.Series:
        """Create Fog Index quintile bins."""
        fog_values = self.df["fog_index"].values
        
        # Handle edge cases
        try:
            bins = pd.qcut(
                fog_values,
                q=self.config["fog_index_bins"],
                labels=[f"Q{i+1}" for i in range(self.config["fog_index_bins"])],
                duplicates="drop",
            )
        except ValueError:
            bins = pd.cut(
                fog_values,
                bins=self.config["fog_index_bins"],
                labels=[f"Q{i+1}" for i in range(self.config["fog_index_bins"])],
            )
        
        return bins
    
    def run_bin_experiment(
        self,
        embedding_type: str,
        bin_label: str,
        mask: np.ndarray,
    ) -> Optional[Dict]:
        """Run experiment for a single embedding type and fog index bin."""
        n_samples = mask.sum()
        if n_samples < 50:
            self.log(f"  Skipping {bin_label}: only {n_samples} samples")
            return None
        
        X = self.embeddings_cache[embedding_type][mask]
        Y = self.df.loc[mask, "target"].values
        
        # Get fog index stats 
        fog_stats = self.df.loc[mask, "fog_index"].describe()
        
        result = self.trainer.train_and_evaluate(
            X=X,
            Y=Y,
            domain=self.domain,
            embedding_type=embedding_type,
            complexity_bin=bin_label,
        )
        
        result_dict = result.to_dict()
        result_dict.update({
            "dataset": self.dataset_name,
            "fog_bin": bin_label,
            "fog_min": fog_stats["min"],
            "fog_max": fog_stats["max"],
            "fog_mean": fog_stats["mean"],
            "n_samples_bin": n_samples,
        })
        
        return result_dict
    
    def run_full_experiment(self, sample_size: Optional[int] = None) -> pd.DataFrame:
        """
        Run the complete Fog Index threshold experiment.
        
        For each embedding type and fog index bin:
        1. Filter data to that bin
        2. Train model
        3. Evaluate and record performance
        """
        self.load_data(sample_size)
        
        # Create fog index bins
        fog_bins = self.create_fog_index_bins()
        unique_bins = fog_bins.dropna().unique()
        
        self.log(f"\nFog Index Bins: {list(unique_bins)}")
        self.log(f"Bin distribution:\n{fog_bins.value_counts().sort_index()}\n")
        
        # Generate all embeddings first
        all_embeddings = (
            self.config["embeddings"]["classical"] +
            self.config["embeddings"]["transformer"]
        )
        
        for emb_type in all_embeddings:
            try:
                self.generate_embeddings(emb_type)
            except Exception as e:
                self.log(f"Error generating {emb_type}: {e}")
        
        # Run experiments for each bin and embedding type
        self.log("\n" + "="*60)
        self.log("RUNNING FOG INDEX EXPERIMENTS")
        self.log("="*60)
        
        for bin_label in tqdm(sorted(unique_bins), desc="Fog Bins"):
            mask = np.array(fog_bins == bin_label)
            
            self.log(f"\n--- Fog Index Bin: {bin_label} (n={mask.sum()}) ---")
            
            for emb_type in all_embeddings:
                if emb_type not in self.embeddings_cache:
                    continue
                
            try:
                    result = self.run_bin_experiment(emb_type, bin_label, mask)
                    if result:
                        self.results.append(result)
                
                        metric = "accuracy" if self.task == "classification" else "r2"
                        score = result.get(metric, result.get("cv_mean", 0))
                        self.log(f"  {emb_type}: {metric}={score:.4f}")
                
            except Exception as e:
                    self.log(f"  Error with {emb_type}: {e}")
        
        # Also run overall 
        self.log("\n--- Overall (no binning) ---")
        for emb_type in all_embeddings:
            if emb_type not in self.embeddings_cache:
                continue
        
            X = self.embeddings_cache[emb_type]
            Y = self.df["target"].values
            
            result = self.trainer.train_and_evaluate(
                X=X, Y=Y,
                domain=self.domain,
                embedding_type=emb_type,
            )
            
            result_dict = result.to_dict()
            result_dict.update({
                "dataset": self.dataset_name,
                "fog_bin": "ALL",
                "fog_min": self.df["fog_index"].min(),
                "fog_max": self.df["fog_index"].max(),
                "fog_mean": self.df["fog_index"].mean(),
                "n_samples_bin": len(Y),
            })
            self.results.append(result_dict)
            
            metric = "accuracy" if self.task == "classification" else "r2"
            score = result_dict.get(metric, result_dict.get("cv_mean", 0))
            self.log(f"  {emb_type}: {metric}={score:.4f}")
        
   
        self.embeddings_cache.clear()
        gc.collect()
        
        return pd.DataFrame(self.results)
    
    def compute_performance_delta(self, results_df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute performance delta: Transformer - Classical
        for each fog index bin.
        """
        classical = self.config["embeddings"]["classical"][0]
        transformer = self.config["embeddings"]["transformer"][0]
        
        metric = "accuracy" if self.task == "classification" else "r2"
        if metric not in results_df.columns:
            metric = "cv_mean"
        
      
        pivot = results_df.pivot_table(
            index="fog_bin",
            columns="embedding_type",
            values=metric,
            aggfunc="mean",
        )
        
        if classical in pivot.columns and transformer in pivot.columns:
            pivot["delta"] = pivot[transformer] - pivot[classical]
            pivot["transformer_wins"] = pivot["delta"] > 0
        
        return pivot


def run_all_experiments(
    datasets: List[str],
    sample_size: Optional[int] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Run fog index experiments across all datasets."""
    all_results = []
        
    for dataset_name in datasets:
        print(f"\n{'#'*60}")
        print(f"# DATASET: {dataset_name.upper()}")
        print(f"{'#'*60}")
        
        try:
            experiment = FogIndexExperiment(dataset_name, verbose=verbose)
            results_df = experiment.run_full_experiment(sample_size)
            all_results.append(results_df)
            
         
            print("\n" + "-"*40)
            print("PERFORMANCE BY FOG INDEX BIN:")
            print("-"*40)
            comparison = experiment.compute_performance_delta(results_df)
            print(comparison.to_string())
            
        except Exception as e:
            print(f"Error with {dataset_name}: {e}")
            import traceback
            traceback.print_exc()
    
    if all_results:
        combined = pd.concat(all_results, ignore_index=True)
        
        # Save results
        output_path = RESULTS_DIR / "fog_index_experiments.csv"
        combined.to_csv(output_path, index=False)
        print(f"\nResults saved to: {output_path}")
        
        return combined
    
        return pd.DataFrame()


def analyze_threshold(results_df: pd.DataFrame) -> Dict:
    """
    Analyze results to find the Fog Index threshold where
    Transformers start outperforming classical methods.
    """
    analysis = {}
    
    for dataset in results_df["dataset"].unique():
        dataset_df = results_df[results_df["dataset"] == dataset]
        
        # Get bins where transformer wins
        tfidf_results = dataset_df[dataset_df["embedding_type"] == "tfidf"]
        sbert_results = dataset_df[dataset_df["embedding_type"] == "sbert"]
        
        if len(tfidf_results) == 0 or len(sbert_results) == 0:
            continue
        
        merged = tfidf_results.merge(
            sbert_results,
            on="fog_bin",
            suffixes=("_tfidf", "_sbert"),
        )
        
        metric = "cv_mean"
        merged["delta"] = merged[f"{metric}_sbert"] - merged[f"{metric}_tfidf"]
        merged["transformer_wins"] = merged["delta"] > 0
        

        threshold_bin = None
        for _, row in merged.sort_values("fog_mean_tfidf").iterrows():
            if row["transformer_wins"] and row["fog_bin"] != "ALL":
                threshold_bin = row["fog_bin"]
                threshold_fog = row["fog_mean_tfidf"]
                break
        
        analysis[dataset] = {
            "comparison": merged,
            "threshold_bin": threshold_bin,
            "threshold_fog_index": threshold_fog if threshold_bin else None,
            "transformer_advantage_bins": merged[merged["transformer_wins"]]["fog_bin"].tolist(),
        }
    
    return analysis


def main():
    parser = argparse.ArgumentParser(
        description="Run Fog Index threshold experiments"
    )
    parser.add_argument(
        "--datasets", nargs="+",
        default=["financial_phrasebank", "bitcoin_tweets", "airbnb_nyc"],
        help="Datasets to run experiments on",
    )
    parser.add_argument(
        "--sample-size", type=int, default=None,
        help="Sample size per dataset (None for full dataset)",
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Reduce verbosity",
    )
    
    args = parser.parse_args()
    
    print("="*60)
    print("FOG INDEX THRESHOLD EXPERIMENT")
    print("Testing: Do Transformers outperform TF-IDF at higher complexity?")
    print("="*60)
    print(f"\nDatasets: {args.datasets}")
    print(f"Sample size: {args.sample_size or 'Full'}")
    
    results_df = run_all_experiments(
        datasets=args.datasets,
        sample_size=args.sample_size,
        verbose=not args.quiet,
    )
    
    if len(results_df) > 0:
        print("\n" + "="*60)
        print("THRESHOLD ANALYSIS")
        print("="*60)
        
        analysis = analyze_threshold(results_df)
        for dataset, result in analysis.items():
            print(f"\n{dataset.upper()}:")
            print(f"  Threshold Fog Index Bin: {result['threshold_bin']}")
            print(f"  Threshold Fog Index: {result['threshold_fog_index']}")
            print(f"  Transformer wins in bins: {result['transformer_advantage_bins']}")


if __name__ == "__main__":
    main()
