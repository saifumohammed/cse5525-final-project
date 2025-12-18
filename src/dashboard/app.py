"""
TASK-5.1: Model Selector Dashboard (Streamlit)

Operationalizes RQ2 findings: Recommends optimal embedding strategy
based on text complexity analysis.

Run with: streamlit run src/dashboard/app.py
"""

import sys
from pathlib import Path
import json

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.complexity_metrics import extract_complexity_metrics

# Paths
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

# Default thresholds (from Phase 4 analysis)
DEFAULT_THRESHOLDS = {
    "finance": {
        "word_count": 8,
        "fog_index": 0.40,
        "entity_density": 0.06,
    },
    "crypto": {
        "word_count": 25,
        "fog_index": 4.50,
        "entity_density": 0.00,
    },
}

# Cost and performance data
COST_DATA = {
    "tfidf": {"flops": 6_000_000, "name": "TF-IDF"},
    "bert-base": {"flops": 22_619_000_000, "name": "BERT"},
    "finbert": {"flops": 22_619_000_000, "name": "FinBERT"},
}

PERFORMANCE_GAIN = {
    "finance": 0.143,  # +14.3%
    "crypto": -0.026,  # -2.6%
}


def load_thresholds() -> dict:
    """Load thresholds from JSON or use defaults."""
    threshold_file = RESULTS_DIR / "roi_visualization.json"
    if threshold_file.exists():
        with open(threshold_file) as f:
            return json.load(f)
    return DEFAULT_THRESHOLDS


def load_threshold_data() -> pd.DataFrame:
    """Load threshold scan results for visualization."""
    csv_file = RESULTS_DIR / "roi_thresholds.csv"
    if csv_file.exists():
        return pd.read_csv(csv_file)
    return pd.DataFrame()


def analyze_text(text: str) -> dict:
    """Analyze text complexity using Phase 2 modules."""
    metrics = extract_complexity_metrics(text)
    return metrics


def get_recommendation(
    metrics: dict,
    domain: str = "finance",
    thresholds: dict = None,
) -> dict:
    """
    Get model recommendation based on complexity analysis.

    Returns:
        Dictionary with recommendation details
    """
    thresholds = thresholds or DEFAULT_THRESHOLDS
    domain_thresholds = thresholds.get(domain, DEFAULT_THRESHOLDS["finance"])

    # Check against thresholds
    word_count = metrics.get("word_count", 0)
    fog_index = metrics.get("fog_index", 0)
    entity_density = metrics.get("entity_density", 0)

    # Use fog_index as primary decision metric (best predictor from RQ2)
    complexity_score = fog_index
    threshold = domain_thresholds.get("fog_index", 4.5)

    # Alternative: composite score
    # complexity_score = (word_count / 50) + (fog_index / 10) + (entity_density * 10)

    if complexity_score >= threshold:
        recommendation = "transformer"
        model_name = "FinBERT" if domain == "finance" else "BERT"
        reason = f"High complexity (Fog Index: {fog_index:.2f} >= {threshold})"
        accuracy_gain = abs(PERFORMANCE_GAIN.get(domain, 0.10)) * 100
        compute_cost = "3,770x more compute"
        verdict = f"Recommended for +{accuracy_gain:.1f}% accuracy gain"
    else:
        recommendation = "classical"
        model_name = "TF-IDF"
        reason = f"Low complexity (Fog Index: {fog_index:.2f} < {threshold})"
        accuracy_gain = 0
        compute_cost = "3,770x savings"
        verdict = "Classical method sufficient - save compute resources"

    return {
        "recommendation": recommendation,
        "model_name": model_name,
        "reason": reason,
        "complexity_score": complexity_score,
        "threshold": threshold,
        "accuracy_gain": accuracy_gain,
        "compute_cost": compute_cost,
        "verdict": verdict,
        "metrics": metrics,
    }


def create_complexity_gauge(score: float, threshold: float) -> go.Figure:
    """Create a gauge chart showing complexity score vs threshold."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=score,
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": "Complexity Score (Fog Index)", "font": {"size": 20}},
            delta={"reference": threshold, "increasing": {"color": "#e74c3c"}},
            gauge={
                "axis": {"range": [0, 20], "tickwidth": 1},
                "bar": {"color": "#3498db"},
                "bgcolor": "white",
                "borderwidth": 2,
                "bordercolor": "gray",
                "steps": [
                    {"range": [0, threshold], "color": "#2ecc71"},
                    {"range": [threshold, 20], "color": "#e74c3c"},
                ],
                "threshold": {
                    "line": {"color": "black", "width": 4},
                    "thickness": 0.75,
                    "value": threshold,
                },
            },
        )
    )

    fig.update_layout(
        height=300,
        margin=dict(l=20, r=20, t=50, b=20),
    )

    return fig


def create_position_chart(
    score: float,
    threshold_df: pd.DataFrame,
    domain: str,
) -> go.Figure:
    """Create chart showing input position on the cost-benefit curve."""
    fig = go.Figure()

    # Filter data for domain
    if "dataset" in threshold_df.columns:
        domain_data = threshold_df[
            threshold_df["dataset"].str.contains(domain, case=False, na=False)
        ]
    else:
        domain_data = threshold_df

    if len(domain_data) > 0 and "bin_mid" not in domain_data.columns:
        domain_data["bin_mid"] = (domain_data["bin_min"] + domain_data["bin_max"]) / 2

    if len(domain_data) > 0:
        # Plot the curve
        domain_data = domain_data.sort_values("bin_mid")

        fig.add_trace(
            go.Scatter(
                x=domain_data["bin_mid"],
                y=domain_data["performance_delta"],
                mode="lines+markers",
                name="Performance Gap",
                line=dict(color="#3498db", width=3),
                marker=dict(size=10),
            )
        )

        # Fill positive region
        fig.add_trace(
            go.Scatter(
                x=domain_data["bin_mid"],
                y=domain_data["performance_delta"].clip(lower=0),
                fill="tozeroy",
                fillcolor="rgba(46, 204, 113, 0.3)",
                line=dict(color="rgba(0,0,0,0)"),
                name="Transformer Advantage",
                showlegend=True,
            )
        )

    # Add reference line at y=0
    fig.add_hline(
        y=0, line_dash="dash", line_color="black", annotation_text="No Benefit"
    )

    # Add marker for current input
    fig.add_trace(
        go.Scatter(
            x=[score],
            y=[0],
            mode="markers",
            name="Your Input",
            marker=dict(size=20, color="#e74c3c", symbol="star"),
        )
    )

    fig.update_layout(
        title="Your Text Position on the Cost-Benefit Curve",
        xaxis_title="Semantic Complexity (Fog Index)",
        yaxis_title="Performance Gap (Transformer - Classical)",
        height=400,
        showlegend=True,
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    )

    return fig


def main():
    st.set_page_config(
        page_title="Model Selector",
        page_icon="🤖",
        layout="wide",
    )

    st.title("Semantic Complexity Model Selector")
    st.markdown(
        """
    **Operationalizing RQ2**: This tool recommends the optimal embedding strategy
    based on your text's semantic complexity. Save 3,770x compute on simple text,
    or gain +14% accuracy on complex text.
    """
    )

    # Sidebar for configuration
    st.sidebar.header("Configuration")
    domain = st.sidebar.selectbox(
        "Select Domain",
        ["finance", "crypto"],
        help="Choose the domain closest to your text type",
    )

    # Load thresholds
    thresholds = load_thresholds()
    threshold_df = load_threshold_data()

    # Display current threshold
    current_threshold = DEFAULT_THRESHOLDS.get(domain, {}).get("fog_index", 4.5)
    st.sidebar.metric("Fog Index Threshold", f"{current_threshold:.2f}")

    # Main input area
    st.header("Input Text")

    # Example texts
    example_finance = "The Federal Reserve's hawkish monetary policy stance, coupled with persistent inflationary pressures and geopolitical uncertainties, has led to increased volatility in equity markets."
    example_crypto = "BTC mooning! HODL gang where u at? LFG!!!"

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Load Finance Example"):
            st.session_state.input_text = example_finance
    with col2:
        if st.button("Load Crypto Example"):
            st.session_state.input_text = example_crypto

    input_text = st.text_area(
        "Paste your text here:",
        value=st.session_state.get("input_text", ""),
        height=150,
        placeholder="Enter a financial news headline or crypto tweet...",
    )

    if st.button("Analyze", type="primary") or input_text:
        if input_text.strip():
            # Analyze text
            with st.spinner("Analyzing text complexity..."):
                metrics = analyze_text(input_text)
                result = get_recommendation(metrics, domain)

            # Display results
            st.header("Analysis Results")

            # Metrics row
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Word Count", metrics.get("word_count", 0))
            with col2:
                st.metric("Fog Index", f"{metrics.get('fog_index', 0):.2f}")
            with col3:
                st.metric("Entity Density", f"{metrics.get('entity_density', 0):.3f}")
            with col4:
                st.metric(
                    "Lexical Diversity",
                    f"{metrics.get('lexical_diversity_ttr', 0):.3f}",
                )

            # Recommendation box
            st.header("Recommendation")

            if result["recommendation"] == "transformer":
                st.success(f"**{result['model_name']}** - {result['verdict']}")
                st.info(
                    f"📊 Expected accuracy gain: **+{result['accuracy_gain']:.1f}%**"
                )
            else:
                st.warning(f"**{result['model_name']}** - {result['verdict']}")
                st.info(f"💰 Compute savings: **{result['compute_cost']}**")

            st.caption(f"Reason: {result['reason']}")

            # Visualizations
            st.header("Visualizations")

            col1, col2 = st.columns(2)

            with col1:
                gauge_fig = create_complexity_gauge(
                    result["complexity_score"],
                    result["threshold"],
                )
                st.plotly_chart(gauge_fig, use_container_width=True)

            with col2:
                if len(threshold_df) > 0:
                    position_fig = create_position_chart(
                        result["complexity_score"],
                        threshold_df,
                        domain,
                    )
                    st.plotly_chart(position_fig, use_container_width=True)
                else:
                    st.info(
                        "Run experiments first to generate threshold data for visualization."
                    )

            # Technical details (collapsible)
            with st.expander("Technical Details"):
                st.json(
                    {
                        "input_length_chars": len(input_text),
                        "complexity_metrics": metrics,
                        "recommendation_details": {
                            k: v for k, v in result.items() if k != "metrics"
                        },
                        "thresholds_used": DEFAULT_THRESHOLDS.get(domain, {}),
                    }
                )
        else:
            st.warning("Please enter some text to analyze.")

    # Footer
    st.markdown("---")
    st.markdown(
        """
    **Research**: Semantic Mediators of Embedding Effectiveness  
    **Key Finding**: Fog Index (syntactic complexity) is the best predictor of when Transformers justify their 3,770x cost.
    """
    )


if __name__ == "__main__":
    main()


