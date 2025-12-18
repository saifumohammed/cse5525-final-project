"""
TASK-3.4: Result Artifact Generation

Visualization functions for research results:
1. Mediation Heatmap: Shows % mediated by domain and mediator
2. Threshold Curve: Shows accuracy vs complexity with crossover point
3. Cost-Benefit Plot: Visualizes ROI across complexity bins
"""

from typing import Dict, List, Optional, Tuple
from pathlib import Path
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns


# Output directory for figures
FIGURES_DIR = Path(__file__).parent.parent.parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)


def set_style():
    """Set consistent plotting style."""
    plt.style.use("seaborn-v0_8-whitegrid")
    sns.set_palette("husl")
    plt.rcParams["figure.figsize"] = (10, 6)
    plt.rcParams["font.size"] = 12
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["axes.labelsize"] = 12


def plot_mediation_heatmap(
    mediation_results: pd.DataFrame,
    value_column: str = "percent_mediated",
    title: str = "Mediation Effects by Domain and Semantic Property",
    figsize: Tuple[int, int] = (12, 8),
    save_path: Optional[Path] = None,
    show_significance: bool = True,
) -> plt.Figure:
    """
    Create a heatmap showing mediation effects.

    X-axis: Domains (Finance, Crypto, Real Estate, etc.)
    Y-axis: Mediators (Sentiment Intensity, Entity Density, etc.)
    Color: Percent Mediated

    Args:
        mediation_results: DataFrame with columns: domain, mediator, percent_mediated
        value_column: Column to use for heatmap values
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure
        show_significance: Mark significant effects with asterisk

    Returns:
        matplotlib Figure
    """
    set_style()

    # Pivot data for heatmap
    # Handle different column naming conventions
    domain_col = "domain" if "domain" in mediation_results.columns else "embedding"
    mediator_col = (
        "mediator" if "mediator" in mediation_results.columns else "mediator_name"
    )

    pivot_df = mediation_results.pivot_table(
        values=value_column,
        index=mediator_col,
        columns=domain_col,
        aggfunc="mean",
    )

    fig, ax = plt.subplots(figsize=figsize)

    # Create heatmap
    hm = sns.heatmap(
        pivot_df,
        annot=True,
        fmt=".1f",
        cmap="RdYlGn",
        center=0,
        linewidths=0.5,
        ax=ax,
        cbar_kws={"label": "% Mediated"},
    )

    # Add significance markers if available
    if show_significance and "significant" in mediation_results.columns:
        sig_pivot = mediation_results.pivot_table(
            values="significant",
            index=mediator_col,
            columns=domain_col,
            aggfunc="first",
        )

        for i, mediator in enumerate(pivot_df.index):
            for j, domain in enumerate(pivot_df.columns):
                if sig_pivot.loc[mediator, domain]:
                    ax.text(
                        j + 0.5,
                        i + 0.75,
                        "*",
                        ha="center",
                        va="center",
                        fontsize=16,
                        fontweight="bold",
                        color="black",
                    )

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Domain / Embedding Type")
    ax.set_ylabel("Semantic Mediator")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")

    return fig


def plot_threshold_curve(
    threshold_results: pd.DataFrame,
    complexity_metric: str = "word_count",
    methods: List[str] = ["tfidf", "bert-base", "finbert"],
    title: str = "Performance vs Semantic Complexity",
    figsize: Tuple[int, int] = (12, 6),
    save_path: Optional[Path] = None,
    highlight_crossover: bool = True,
) -> plt.Figure:
    """
    Plot accuracy curves across complexity levels.

    Shows where Transformer performance crosses over Classical.

    Args:
        threshold_results: DataFrame with threshold scan results
        complexity_metric: Which complexity metric to plot
        methods: List of methods to include
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure
        highlight_crossover: Whether to mark crossover point

    Returns:
        matplotlib Figure
    """
    set_style()

    fig, ax = plt.subplots(figsize=figsize)

    # Filter to complexity metric
    df = threshold_results[
        threshold_results["complexity_metric"] == complexity_metric
    ].copy()

    if len(df) == 0:
        print(f"No data for complexity metric: {complexity_metric}")
        return fig

    # Get bin midpoints for x-axis
    df["bin_mid"] = (df["bin_min"] + df["bin_max"]) / 2
    df = df.sort_values("bin_mid")

    # Plot classical and transformer
    colors = {"classical": "#3498db", "transformer": "#e74c3c", "delta": "#2ecc71"}

    ax.plot(
        df["bin_mid"],
        df["classical_score"],
        marker="o",
        linewidth=2,
        markersize=8,
        label="Classical (TF-IDF)",
        color=colors["classical"],
    )

    ax.plot(
        df["bin_mid"],
        df["transformer_score"],
        marker="s",
        linewidth=2,
        markersize=8,
        label="Transformer (BERT)",
        color=colors["transformer"],
    )

    # Highlight crossover region
    if highlight_crossover:
        crossover_idx = None
        for i in range(len(df) - 1):
            if (
                df.iloc[i]["classical_score"] >= df.iloc[i]["transformer_score"]
                and df.iloc[i + 1]["classical_score"]
                < df.iloc[i + 1]["transformer_score"]
            ):
                crossover_idx = i
                break

        if crossover_idx is not None:
            crossover_x = (
                df.iloc[crossover_idx]["bin_mid"]
                + df.iloc[crossover_idx + 1]["bin_mid"]
            ) / 2
            ax.axvline(
                crossover_x,
                color="gray",
                linestyle="--",
                alpha=0.7,
                label=f"Crossover (~{crossover_x:.0f})",
            )
            ax.fill_betweenx(
                [
                    df["classical_score"].min() - 0.05,
                    df["transformer_score"].max() + 0.05,
                ],
                crossover_x,
                df["bin_mid"].max(),
                alpha=0.1,
                color=colors["transformer"],
            )

    ax.set_xlabel(f"Semantic Complexity ({complexity_metric})")
    ax.set_ylabel("Performance Score")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")

    return fig


def plot_cost_benefit(
    threshold_results: pd.DataFrame,
    complexity_metric: str = "word_count",
    title: str = "Cost-Benefit Analysis: Transformer vs Classical",
    figsize: Tuple[int, int] = (14, 5),
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Visualize cost-benefit tradeoff across complexity bins.

    Left panel: Performance delta by bin
    Right panel: ROI by bin (highlighting breakeven)

    Args:
        threshold_results: DataFrame with threshold scan results
        complexity_metric: Which complexity metric to plot
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure

    Returns:
        matplotlib Figure
    """
    set_style()

    df = threshold_results[
        threshold_results["complexity_metric"] == complexity_metric
    ].copy()

    if len(df) == 0:
        print(f"No data for complexity metric: {complexity_metric}")
        return plt.figure()

    df = df.sort_values("bin_min")

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Left: Performance Delta
    ax1 = axes[0]
    colors = ["#2ecc71" if d > 0 else "#e74c3c" for d in df["performance_delta"]]
    bars1 = ax1.bar(df["bin_label"], df["performance_delta"], color=colors, alpha=0.8)
    ax1.axhline(0, color="black", linewidth=0.5)
    ax1.set_xlabel(f"Complexity Bin ({complexity_metric})")
    ax1.set_ylabel("Performance Delta (Transformer - Classical)")
    ax1.set_title("Performance Improvement")

    # Add value labels
    for bar, val in zip(bars1, df["performance_delta"]):
        height = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{val:.3f}",
            ha="center",
            va="bottom" if height > 0 else "top",
            fontsize=10,
        )

    # Right: ROI
    ax2 = axes[1]
    colors = ["#2ecc71" if b else "#e74c3c" for b in df["breakeven"]]
    bars2 = ax2.bar(df["bin_label"], df["roi"], color=colors, alpha=0.8)
    ax2.axhline(0, color="black", linewidth=0.5)
    ax2.set_xlabel(f"Complexity Bin ({complexity_metric})")
    ax2.set_ylabel("ROI (Performance / log(Cost Ratio))")
    ax2.set_title("Return on Investment")

    # Legend for breakeven
    green_patch = mpatches.Patch(color="#2ecc71", label="Transformer Justified")
    red_patch = mpatches.Patch(color="#e74c3c", label="Classical Preferred")
    ax2.legend(handles=[green_patch, red_patch], loc="best")

    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")

    return fig


def plot_embedding_comparison(
    results_df: pd.DataFrame,
    metric: str = "r2",
    group_by: str = "domain",
    title: str = "Embedding Performance Comparison",
    figsize: Tuple[int, int] = (12, 6),
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Compare embedding performance across domains.

    Args:
        results_df: DataFrame from ModelTrainer
        metric: Performance metric to plot (r2, rmse, accuracy, f1)
        group_by: How to group bars (domain or embedding_type)
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure

    Returns:
        matplotlib Figure
    """
    set_style()

    fig, ax = plt.subplots(figsize=figsize)

    # Pivot for grouped bar chart
    if group_by == "domain":
        pivot_df = results_df.pivot_table(
            values=metric,
            index="domain",
            columns="embedding_type",
            aggfunc="mean",
        )
    else:
        pivot_df = results_df.pivot_table(
            values=metric,
            index="embedding_type",
            columns="domain",
            aggfunc="mean",
        )

    pivot_df.plot(kind="bar", ax=ax, width=0.8)

    ax.set_xlabel(group_by.replace("_", " ").title())
    ax.set_ylabel(metric.upper())
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(title="Embedding" if group_by == "domain" else "Domain")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")

    return fig


def plot_140_word_boundary(
    boundary_results: pd.DataFrame,
    title: str = "140-Word Boundary Hypothesis",
    figsize: Tuple[int, int] = (12, 5),
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Visualize the 140-word boundary hypothesis from doc.md.

    Args:
        boundary_results: DataFrame from analyze_140_word_boundary()
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure

    Returns:
        matplotlib Figure
    """
    set_style()

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Left: Delta by threshold
    ax1 = axes[0]
    ax1.plot(
        boundary_results["threshold"],
        boundary_results["delta_below"],
        marker="o",
        label="Below Threshold",
        color="#3498db",
    )
    ax1.plot(
        boundary_results["threshold"],
        boundary_results["delta_above"],
        marker="s",
        label="Above Threshold",
        color="#e74c3c",
    )
    ax1.axhline(0, color="black", linewidth=0.5, linestyle="--")
    ax1.axvline(
        140, color="gray", linewidth=2, linestyle="--", alpha=0.7, label="140-word line"
    )
    ax1.set_xlabel("Word Count Threshold")
    ax1.set_ylabel("Performance Delta (Transformer - Classical)")
    ax1.set_title("Performance Delta by Threshold")
    ax1.legend()

    # Right: Delta improvement
    ax2 = axes[1]
    colors = [
        "#2ecc71" if d > 0 else "#e74c3c" for d in boundary_results["delta_improvement"]
    ]
    ax2.bar(
        boundary_results["threshold"].astype(str),
        boundary_results["delta_improvement"],
        color=colors,
    )
    ax2.axhline(0, color="black", linewidth=0.5)
    ax2.set_xlabel("Word Count Threshold")
    ax2.set_ylabel("Delta Improvement (Above - Below)")
    ax2.set_title("Transformer Advantage Above vs Below Threshold")

    # Highlight best threshold
    best_idx = boundary_results["delta_improvement"].idxmax()
    best_threshold = boundary_results.loc[best_idx, "threshold"]
    ax2.axvline(
        list(boundary_results["threshold"].astype(str)).index(str(best_threshold)),
        color="gold",
        linewidth=2,
        linestyle="--",
        label=f"Best: {best_threshold} words",
    )
    ax2.legend()

    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")

    return fig


def generate_all_figures(
    mediation_results: Optional[pd.DataFrame] = None,
    threshold_results: Optional[pd.DataFrame] = None,
    boundary_results: Optional[pd.DataFrame] = None,
    trainer_results: Optional[pd.DataFrame] = None,
    output_dir: Optional[Path] = None,
) -> Dict[str, plt.Figure]:
    """
    Generate all research figures.

    Args:
        mediation_results: From mediation analysis
        threshold_results: From threshold scanner
        boundary_results: From 140-word boundary analysis
        trainer_results: From ModelTrainer
        output_dir: Directory to save figures

    Returns:
        Dict mapping figure names to Figure objects
    """
    output_dir = output_dir or FIGURES_DIR
    output_dir.mkdir(exist_ok=True)

    figures = {}

    if mediation_results is not None:
        figures["mediation_heatmap"] = plot_mediation_heatmap(
            mediation_results,
            save_path=output_dir / "mediation_heatmap.png",
        )

    if threshold_results is not None:
        figures["threshold_curve"] = plot_threshold_curve(
            threshold_results,
            save_path=output_dir / "threshold_curve.png",
        )
        figures["cost_benefit"] = plot_cost_benefit(
            threshold_results,
            save_path=output_dir / "cost_benefit.png",
        )

    if boundary_results is not None:
        figures["boundary_140"] = plot_140_word_boundary(
            boundary_results,
            save_path=output_dir / "140_word_boundary.png",
        )

    if trainer_results is not None:
        figures["embedding_comparison"] = plot_embedding_comparison(
            trainer_results,
            save_path=output_dir / "embedding_comparison.png",
        )

    print(f"\nGenerated {len(figures)} figures in {output_dir}")
    return figures


# =============================================================================
# TASK-4.4: Paper Artifact Generation - Final Figures
# =============================================================================


def plot_figure1_the_gap(
    results_df: pd.DataFrame,
    metric: str = "accuracy",
    title: str = "Figure 1: The Performance Gap",
    figsize: Tuple[int, int] = (14, 6),
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Figure 1 (The Gap): Bar chart comparing Transformer vs Classical accuracy.

    Annotated with "Percent Improvement" for each domain.

    Args:
        results_df: DataFrame with columns: domain, embedding_type, accuracy/r2
        metric: Performance metric to plot
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure

    Returns:
        matplotlib Figure
    """
    set_style()

    # Filter to overall results (no complexity bins)
    df = (
        results_df[results_df["complexity_bin"].isna()].copy()
        if "complexity_bin" in results_df.columns
        else results_df.copy()
    )

    # Pivot to get Classical vs Transformer by domain
    # Identify classical and transformer embeddings
    classical_keywords = ["tfidf", "bow", "word2vec"]
    transformer_keywords = ["bert", "distilbert", "finbert", "transformer"]

    df["method"] = df["embedding_type"].apply(
        lambda x: (
            "Classical"
            if any(k in x.lower() for k in classical_keywords)
            else "Transformer"
        )
    )

    # Auto-detect metric per domain: use r2 for regression (where accuracy=0), accuracy otherwise
    df["metric_value"] = df.apply(
        lambda row: row["r2"] if row.get("accuracy", 0) == 0 and "r2" in df.columns else row.get("accuracy", 0),
        axis=1
    )

    # Aggregate by domain and method using the appropriate metric
    summary = df.groupby(["domain", "method"])["metric_value"].mean().unstack(fill_value=0)

    if "Classical" not in summary.columns or "Transformer" not in summary.columns:
        print("Warning: Missing Classical or Transformer results")
        return plt.figure()

    fig, ax = plt.subplots(figsize=figsize)

    x = np.arange(len(summary.index))
    width = 0.35

    # Bars
    bars1 = ax.bar(
        x - width / 2,
        summary["Classical"],
        width,
        label="Classical (TF-IDF)",
        color="#3498db",
        alpha=0.8,
    )
    bars2 = ax.bar(
        x + width / 2,
        summary["Transformer"],
        width,
        label="Transformer (BERT)",
        color="#e74c3c",
        alpha=0.8,
    )

    # Add percent improvement annotations
    for i, (domain, row) in enumerate(summary.iterrows()):
        classical = row["Classical"]
        transformer = row["Transformer"]
        if classical != 0:  # Handle negative values (regression tasks)
            improvement = ((transformer - classical) / abs(classical)) * 100
            color = "#2ecc71" if improvement > 0 else "#e74c3c"
            ax.annotate(
                f"{improvement:+.1f}%",
                xy=(i + width / 2, transformer),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
                color=color,
            )

    ax.set_xlabel("Domain")
    ax.set_ylabel(f"Performance (ACCURACY)")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(summary.index, rotation=45, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    
    # Add note for mixed metrics
    ax.text(
        0.99, 0.01,
        "Note: Classification domains use Accuracy, Regression domains use R²",
        transform=ax.transAxes,
        fontsize=8,
        ha='right',
        va='bottom',
        style='italic',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3)
    )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {save_path}")

    return fig


def plot_figure2_the_mechanism(
    mediation_df: pd.DataFrame,
    title: str = "Figure 2: Semantic Mediation Effects",
    figsize: Tuple[int, int] = (12, 8),
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Figure 2 (The Mechanism): Heatmap of Mediation Effects.

    Rows = Domains, Cols = Mediators, Cell = Intensity (% Mediated)

    Args:
        mediation_df: DataFrame with domain, mediator, percent_mediated columns
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure

    Returns:
        matplotlib Figure
    """
    set_style()

    # Determine column names
    domain_col = "domain" if "domain" in mediation_df.columns else "dataset"
    mediator_col = "mediator" if "mediator" in mediation_df.columns else "mediator_name"

    # Pivot for heatmap
    pivot = mediation_df.pivot_table(
        values="percent_mediated",
        index=domain_col,
        columns=mediator_col,
        aggfunc="mean",
    )

    fig, ax = plt.subplots(figsize=figsize)

    # Create heatmap with custom colormap
    cmap = sns.diverging_palette(220, 20, as_cmap=True)

    hm = sns.heatmap(
        pivot,
        annot=True,
        fmt=".1f",
        cmap=cmap,
        center=0,
        linewidths=1,
        ax=ax,
        cbar_kws={"label": "% Effect Mediated", "shrink": 0.8},
        annot_kws={"fontsize": 11},
    )

    # Add significance markers if available
    if "significant" in mediation_df.columns:
        sig_pivot = mediation_df.pivot_table(
            values="significant",
            index=domain_col,
            columns=mediator_col,
            aggfunc="any",
        )

        for i, domain in enumerate(pivot.index):
            for j, mediator in enumerate(pivot.columns):
                try:
                    if sig_pivot.loc[domain, mediator]:
                        ax.text(
                            j + 0.5,
                            i + 0.85,
                            "*",
                            ha="center",
                            va="center",
                            fontsize=14,
                            fontweight="bold",
                            color="black",
                        )
                except KeyError:
                    pass

    ax.set_title(title, fontsize=14, fontweight="bold", pad=20)
    ax.set_xlabel("Semantic Mediator", fontsize=12)
    ax.set_ylabel("Domain", fontsize=12)

    # Rotate x labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {save_path}")

    return fig


def plot_figure3_the_threshold(
    threshold_df: pd.DataFrame,
    complexity_metric: str = "word_count",
    title: str = "Figure 3: The Semantic Complexity Threshold",
    figsize: Tuple[int, int] = (12, 6),
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Figure 3 (The Threshold): Performance Gap vs Semantic Complexity.

    X-axis = Semantic Complexity
    Y-axis = Performance Gap (Transformer - Classical)
    Horizontal line at Y=0 (No Benefit)

    Shows that for Low Complexity, gap is near 0 (or negative).
    For High Complexity, gap increases significantly.

    Args:
        threshold_df: DataFrame with threshold scan results
        complexity_metric: Which metric to plot
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure

    Returns:
        matplotlib Figure
    """
    set_style()

    # Filter to specific complexity metric
    df = threshold_df[threshold_df["complexity_metric"] == complexity_metric].copy()

    if len(df) == 0:
        # Try all data
        df = threshold_df.copy()

    # Calculate bin midpoints
    df["bin_mid"] = (df["bin_min"] + df["bin_max"]) / 2

    # Group by dataset if multiple
    if "dataset" in df.columns:
        datasets = df["dataset"].unique()
    else:
        datasets = ["All"]
        df["dataset"] = "All"

    fig, ax = plt.subplots(figsize=figsize)

    colors = plt.cm.Set2(np.linspace(0, 1, len(datasets)))

    for dataset, color in zip(datasets, colors):
        subset = df[df["dataset"] == dataset].sort_values("bin_mid")

        ax.plot(
            subset["bin_mid"],
            subset["performance_delta"],
            marker="o",
            linewidth=2,
            markersize=8,
            label=dataset,
            color=color,
        )

        # Fill area above zero (Transformer advantage)
        ax.fill_between(
            subset["bin_mid"],
            0,
            subset["performance_delta"],
            where=subset["performance_delta"] > 0,
            alpha=0.2,
            color=color,
        )

    # Reference line at Y=0
    ax.axhline(0, color="black", linewidth=2, linestyle="--", alpha=0.7)
    ax.text(
        df["bin_mid"].max() * 0.95,
        0.005,
        "No Benefit Line",
        ha="right",
        va="bottom",
        fontsize=10,
        style="italic",
    )

    # Find and mark crossover point
    for dataset in datasets:
        subset = df[df["dataset"] == dataset].sort_values("bin_mid")
        deltas = subset["performance_delta"].values
        mids = subset["bin_mid"].values

        # Find where delta crosses zero
        for i in range(len(deltas) - 1):
            if deltas[i] <= 0 and deltas[i + 1] > 0:
                # Linear interpolation for crossover point
                slope = (deltas[i + 1] - deltas[i]) / (mids[i + 1] - mids[i])
                crossover = mids[i] - deltas[i] / slope
                ax.axvline(crossover, color="gray", linestyle=":", alpha=0.5)
                ax.text(
                    crossover,
                    ax.get_ylim()[1] * 0.9,
                    f"Threshold: {crossover:.0f}",
                    ha="center",
                    fontsize=9,
                    bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
                )
                break

    ax.set_xlabel(
        f"Semantic Complexity ({complexity_metric.replace('_', ' ').title()})"
    )
    ax.set_ylabel("Performance Gap (Transformer - Classical)")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(title="Domain", loc="upper left")
    ax.grid(True, alpha=0.3)

    # Add annotation explaining the interpretation
    ax.annotate(
        "Transformer\nAdvantage",
        xy=(df["bin_mid"].max() * 0.8, df["performance_delta"].max() * 0.7),
        fontsize=10,
        ha="center",
        color="#2ecc71",
        fontweight="bold",
    )
    ax.annotate(
        "Classical\nPreferred",
        xy=(df["bin_mid"].min() * 1.5, df["performance_delta"].min() * 0.5),
        fontsize=10,
        ha="center",
        color="#e74c3c",
        fontweight="bold",
    )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {save_path}")

    return fig


def generate_paper_figures(
    experiment_results: Optional[pd.DataFrame] = None,
    mediation_results: Optional[pd.DataFrame] = None,
    threshold_results: Optional[pd.DataFrame] = None,
    output_dir: Optional[Path] = None,
) -> Dict[str, plt.Figure]:
    """
    Generate all figures for the research paper.

    Args:
        experiment_results: From run_experiments.py
        mediation_results: From analyze_mediation.py
        threshold_results: From analyze_roi.py
        output_dir: Directory to save figures

    Returns:
        Dict mapping figure names to Figure objects
    """
    output_dir = output_dir or FIGURES_DIR
    output_dir.mkdir(exist_ok=True)

    figures = {}

    if experiment_results is not None and len(experiment_results) > 0:
        figures["figure1_gap"] = plot_figure1_the_gap(
            experiment_results,
            save_path=output_dir / "figure1_performance_gap.png",
        )

    if mediation_results is not None and len(mediation_results) > 0:
        figures["figure2_mechanism"] = plot_figure2_the_mechanism(
            mediation_results,
            save_path=output_dir / "figure2_mediation_heatmap.png",
        )

    if threshold_results is not None and len(threshold_results) > 0:
        figures["figure3_threshold"] = plot_figure3_the_threshold(
            threshold_results,
            save_path=output_dir / "figure3_complexity_threshold.png",
        )

    print(f"\nGenerated {len(figures)} paper figures in {output_dir}")
    return figures


if __name__ == "__main__":
    # Test with synthetic data
    np.random.seed(42)

    # Synthetic mediation results
    mediation_df = pd.DataFrame(
        {
            "domain": [
                "Finance",
                "Finance",
                "Crypto",
                "Crypto",
                "Real Estate",
                "Real Estate",
            ],
            "mediator": [
                "Entity Density",
                "Sentiment",
                "Entity Density",
                "Sentiment",
                "Entity Density",
                "Sentiment",
            ],
            "percent_mediated": [35.2, 22.1, 15.8, 45.3, 28.4, 18.9],
            "significant": [True, True, False, True, True, False],
        }
    )

    # Synthetic threshold results
    threshold_df = pd.DataFrame(
        {
            "complexity_metric": ["word_count"] * 5,
            "bin_label": ["Very Low", "Low", "Medium", "High", "Very High"],
            "bin_min": [0, 50, 100, 150, 200],
            "bin_max": [50, 100, 150, 200, 300],
            "classical_score": [0.65, 0.62, 0.58, 0.55, 0.50],
            "transformer_score": [0.60, 0.63, 0.68, 0.72, 0.78],
            "performance_delta": [-0.05, 0.01, 0.10, 0.17, 0.28],
            "roi": [-0.02, 0.005, 0.04, 0.07, 0.11],
            "breakeven": [False, False, True, True, True],
        }
    )

    print("Generating test figures...")
    FIGURES_DIR.mkdir(exist_ok=True)

    fig1 = plot_mediation_heatmap(
        mediation_df,
        save_path=FIGURES_DIR / "test_mediation.png",
    )

    fig2 = plot_threshold_curve(
        threshold_df,
        save_path=FIGURES_DIR / "test_threshold.png",
    )

    fig3 = plot_cost_benefit(
        threshold_df,
        save_path=FIGURES_DIR / "test_cost_benefit.png",
    )

    print("Test figures generated!")
    plt.show()
