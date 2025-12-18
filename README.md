# Semantic Mediators of Embedding Effectiveness

**CSE 5525 Final Project**: Cross-Domain Analysis of Complexity Thresholds and Cost-Utility Optimization

---

## Overview

This project investigates the semantic properties that mediate the effectiveness of text embeddings across domains with contrasting linguistic characteristics. We compare three embedding strategies:

1. **TF-IDF** (Classical baseline)
2. **SBERT (frozen)** (Pre-trained sentence embeddings)
3. **DistilBERT (fine-tuned)** (End-to-end training)

Through Baron-Kenny mediation analysis, we identify the **Fog Index** (syntactic complexity) as the primary mediator, explaining 64.4% of embedding effectiveness in formal financial text but less than 2% in informal cryptocurrency discourse.

## Key Findings

| Domain | TF-IDF | SBERT (frozen) | DistilBERT (tuned) | Best Gain |
|--------|--------|----------------|---------------------|-----------|
| Finance | 65.5% | 74.5% | **80.0%** | +22.1% vs TF-IDF |
| Crypto | 68.5% | 64.0% | **72.0%** | +5.1% vs TF-IDF |
| Real Estate | 0.122 R^2 | 0.214 R^2 | **0.524 R^2** | +330% vs TF-IDF |

**Key Insight**: Fine-tuning unlocks Transformer potential in informal domains where frozen embeddings fail. While frozen SBERT underperforms TF-IDF in Crypto (64.0% vs 68.5%), fine-tuned DistilBERT surpasses both (72.0%).

### Mediation Analysis Results

| Domain | Mediator | % Mediated | Significant |
|--------|----------|------------|-------------|
| Finance | Fog Index | **64.4%** | Yes* |
| Finance | Entity Density | -27.1% | Yes* |
| Crypto | Fog Index | 2.0% | No |
| Real Estate | Entity Density | **15.0%** | Yes* |

### Cost-Benefit Summary

- **Cost Ratio**: Transformers are 3,770x more expensive than TF-IDF
- **Fine-tuning ROI**: 15-20x training cost yields positive returns across all domains
- **Threshold**: Fog Index >= 4.5 justifies frozen Transformer cost; fine-tuning eliminates this limitation

---

## Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/saifumohammed/5525-test-1.git
cd 5525-test-1
```

### 2. Create Environment

**Option A: Conda (Recommended)**
```bash
conda env create -f environment.yml
conda activate semantic-mediators
```

**Option B: pip**
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

### 3. Download Datasets

```bash
python download_datasets.py --all
```

Downloads from Hugging Face (~100MB total):
- **Finance**: Financial PhraseBank (5K samples)
- **Crypto**: Bitcoin Tweets (97K samples)  
- **Real Estate**: Airbnb NYC (49K samples)

### 4. Download Models

```bash
python download_models.py --all
```

Downloads pre-trained models and NLP resources:
- BERT-base, DistilBERT, FinBERT, SBERT
- NLTK data (VADER, punkt, stopwords)
- spaCy English model (en_core_web_sm)

---

## Reproducing Main Results

### All Experiments

```bash
# Step 1: Run base experiments with frozen embeddings
python scripts/run_experiments.py \
    --datasets financial_phrasebank bitcoin_tweets airbnb_nyc \
    --sample-size 5000

# Step 2: Run fine-tuning experiments
python scripts/run_finetuning_experiment.py \
    --datasets financial_phrasebank bitcoin_tweets airbnb_nyc \
    --sample-size 1000

# Step 3: Mediation analysis (RQ1)
python scripts/analyze_mediation.py \
    --datasets financial_phrasebank bitcoin_tweets airbnb_nyc \
    --sample-size 5000

# Step 4: ROI and threshold analysis (RQ2)
python scripts/analyze_roi.py \
    --datasets financial_phrasebank bitcoin_tweets airbnb_nyc \
    --sample-size 5000

# Step 5: Generate figures
python scripts/generate_finetuning_figures.py
```

### Core Results Only

```bash
# Reproduce Table 5 (Fine-tuning comparison) from the paper
python scripts/run_finetuning_experiment.py --sample-size 1000
```

### Hyperparameter Tuning

```bash
python scripts/run_hyperparameter_tuning.py \
    --datasets financial_phrasebank airbnb_nyc \
    --embeddings tfidf sbert \
    --sample-size 1500
```

---

## Research Questions

**RQ1: What semantic properties mediate embedding effectiveness?**

> The Fog Index (syntactic complexity) mediates 64.4% of embedding effectiveness in formal domains (Finance), but less than 2% in informal domains (Crypto). This explains why Transformers excel in Finance but struggle with crypto slang.

**RQ2: At what complexity threshold do Transformers justify their cost?**

> With frozen embeddings, Fog Index >= 4.5 is the breakeven threshold. However, fine-tuning eliminates this limitation, achieving positive ROI across all complexity levels.

---

## Practical Guidelines

Based on our findings:

1. **If labeled data is available (>=1,000 samples)**: Fine-tune DistilBERT
   - Consistent gains: +7.4% (Finance), +12.5% (Crypto), +145% (Real Estate)

2. **For regression tasks**: Always fine-tune
   - Frozen embeddings achieve only 0.214 R^2 vs 0.524 R^2 with fine-tuning

3. **For resource-constrained classification**: Use frozen SBERT
   - 74.5% accuracy in Finance at 15x lower training cost

4. **For severely compute-limited settings**: Use TF-IDF
   - Competitive on informal text at 100x lower cost

5. **Apply strong regularization**: Use alpha >= 100 for Ridge with dense embeddings

---

## Fine-tuning Configuration

```python
# DistilBERT fine-tuning
learning_rate = 1e-5
warmup_ratio = 0.1
label_smoothing = 0.1  
batch_size = 16
max_epochs = 5
early_stopping_patience = 2
```

---

## Testing

```bash
pytest tests/ -v
```

---

---

## License

For academic use only.
