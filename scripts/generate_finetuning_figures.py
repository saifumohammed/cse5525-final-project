"""
Generate figures for fine-tuning comparison results.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 13

FIGURES_DIR = Path(__file__).parent.parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

# Results from our experiments
RESULTS = {
    'Finance': {
        'TF-IDF': 0.655,
        'SBERT (frozen)': 0.745,
        'DistilBERT (fine-tuned)': 0.800,
    },
    'Crypto': {
        'TF-IDF': 0.685,
        'SBERT (frozen)': 0.640,
        'DistilBERT (fine-tuned)': 0.720,
    },
    'Real Estate': {
        'TF-IDF': 0.122,
        'SBERT (frozen)': 0.214,
        'DistilBERT (fine-tuned)': 0.524,
    },
}

TRAINING_TIMES = {
    'Finance': {'TF-IDF': 2.3, 'SBERT (frozen)': 5.3, 'DistilBERT (fine-tuned)': 78.4},
    'Crypto': {'TF-IDF': 0.3, 'SBERT (frozen)': 4.2, 'DistilBERT (fine-tuned)': 42.4},
    'Real Estate': {'TF-IDF': 0.3, 'SBERT (frozen)': 3.0, 'DistilBERT (fine-tuned)': 65.4},
}


def create_performance_comparison():
    """Create bar chart comparing all three methods across domains."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    domains = list(RESULTS.keys())
    methods = ['TF-IDF', 'SBERT (frozen)', 'DistilBERT (fine-tuned)']
    colors = ['#2ecc71', '#3498db', '#e74c3c']
    
    x = np.arange(len(domains))
    width = 0.25
    
    for i, method in enumerate(methods):
        values = [RESULTS[d][method] for d in domains]
        bars = ax.bar(x + i*width, values, width, label=method, color=colors[i], edgecolor='black', linewidth=0.5)
        
        # Add value labels
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.annotate(f'{val:.3f}',
                       xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=9)
    
    ax.set_xlabel('Domain')
    ax.set_ylabel('Performance (Accuracy / R²)')
    ax.set_title('Fine-tuning vs Frozen Embeddings: Performance Comparison')
    ax.set_xticks(x + width)
    ax.set_xticklabels(domains)
    ax.legend(loc='upper left')
    ax.set_ylim(0, 1.0)
    
    # Add note about metrics
    ax.text(0.98, 0.02, 'Finance/Crypto: Accuracy | Real Estate: R²',
            transform=ax.transAxes, ha='right', va='bottom', fontsize=9, style='italic')
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'figure4_finetuning_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {FIGURES_DIR / 'figure4_finetuning_comparison.png'}")


def create_delta_chart():
    """Create chart showing performance delta vs frozen embeddings."""
    fig, ax = plt.subplots(figsize=(9, 5))
    
    domains = list(RESULTS.keys())
    
    # Calculate deltas vs frozen SBERT
    delta_tfidf = [RESULTS[d]['TF-IDF'] - RESULTS[d]['SBERT (frozen)'] for d in domains]
    delta_finetuned = [RESULTS[d]['DistilBERT (fine-tuned)'] - RESULTS[d]['SBERT (frozen)'] for d in domains]
    
    x = np.arange(len(domains))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, delta_tfidf, width, label='TF-IDF vs Frozen', 
                   color='#2ecc71', edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x + width/2, delta_finetuned, width, label='Fine-tuned vs Frozen',
                   color='#e74c3c', edgecolor='black', linewidth=0.5)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            va = 'bottom' if height >= 0 else 'top'
            offset = 3 if height >= 0 else -3
            ax.annotate(f'{height:+.3f}',
                       xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, offset),
                       textcoords="offset points",
                       ha='center', va=va, fontsize=9)
    
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.set_xlabel('Domain')
    ax.set_ylabel('Performance Delta vs SBERT (frozen)')
    ax.set_title('Performance Gain from Fine-tuning vs Classical Methods')
    ax.set_xticks(x)
    ax.set_xticklabels(domains)
    ax.legend()
    
    # Shade positive region
    ax.axhspan(0, ax.get_ylim()[1], alpha=0.1, color='green')
    ax.axhspan(ax.get_ylim()[0], 0, alpha=0.1, color='red')
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'figure5_finetuning_delta.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {FIGURES_DIR / 'figure5_finetuning_delta.png'}")


def create_cost_benefit_chart():
    """Create chart showing cost vs benefit tradeoff."""
    fig, ax = plt.subplots(figsize=(9, 6))
    
    domains = list(RESULTS.keys())
    methods = ['TF-IDF', 'SBERT (frozen)', 'DistilBERT (fine-tuned)']
    markers = ['s', 'o', '^']
    colors = ['#2ecc71', '#3498db', '#e74c3c']
    
    for i, method in enumerate(methods):
        times = [TRAINING_TIMES[d][method] for d in domains]
        scores = [RESULTS[d][method] for d in domains]
        
        ax.scatter(times, scores, s=150, marker=markers[i], c=colors[i], 
                  label=method, edgecolors='black', linewidth=0.5, zorder=3)
        
        # Add domain labels
        for t, s, d in zip(times, scores, domains):
            ax.annotate(d, (t, s), xytext=(5, 5), textcoords='offset points', fontsize=8)
    
    ax.set_xlabel('Training Time (seconds)')
    ax.set_ylabel('Performance (Accuracy / R²)')
    ax.set_title('Cost-Benefit Analysis: Training Time vs Performance')
    ax.set_xscale('log')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'figure6_cost_benefit.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {FIGURES_DIR / 'figure6_cost_benefit.png'}")


def create_domain_summary():
    """Create summary table as figure."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis('off')
    
    # Data for table
    data = [
        ['Finance', '0.655', '0.745', '0.800', '+7.4%', 'Fine-tune'],
        ['Crypto', '0.685', '0.640', '0.720', '+12.5%', 'Fine-tune'],
        ['Real Estate', '0.122', '0.214', '0.524', '+145%', 'Fine-tune'],
    ]
    
    columns = ['Domain', 'TF-IDF', 'SBERT\n(frozen)', 'DistilBERT\n(fine-tuned)', 
               'Fine-tune\nvs Frozen', 'Best\nMethod']
    
    table = ax.table(cellText=data, colLabels=columns, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.8)
    

    for i in range(len(columns)):
        table[(0, i)].set_facecolor('#34495e')
        table[(0, i)].set_text_props(color='white', weight='bold')
    
    # Highlight best values (fine-tune column and recommendation)
    for row_idx, row in enumerate(data, start=1):
        table[(row_idx, 3)].set_facecolor('#d5f5e3')  # Fine-tuned score
        table[(row_idx, 4)].set_facecolor('#d5f5e3')  # Delta
        table[(row_idx, 5)].set_facecolor('#d5f5e3')  # Best method
    
    ax.set_title('Summary: Fine-tuning vs Frozen Embeddings Across Domains', 
                 fontsize=14, weight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'figure7_summary_table.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {FIGURES_DIR / 'figure7_summary_table.png'}")


if __name__ == "__main__":
    print("Generating fine-tuning comparison figures...")
    create_performance_comparison()
    create_delta_chart()
    create_cost_benefit_chart()
    create_domain_summary()
    print("\nAll figures generated successfully!")

