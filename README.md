# HAR-MLP: Hybrid Attention Residual MLP for Bug/Feature Classification

A lightweight deep learning model that classifies software issue reports (GitHub & JIRA) as **Bug** or **Feature Request** using a novel combination of handcrafted NLP features and self-attention.

## Architecture

```
Issue Text (title + body)
        │
   Word2Vec (128-dim, CBOW)
        │
   ┌────┴──────────────────────────┐
   │  Feature Engineering          │
   │  ├─ TF-IDF Weighted Avg       │  (128-dim)
   │  ├─ Multi-Pooling (mean/max/std)│ (384-dim)
   │  └─ DCT Coefficients          │  (2560-dim)
   └────────────────┬──────────────┘
                    │
        Multi-Head Self-Attention (4 heads)
                    │
             Mean Pooling → Projection
                    │
         ┌──────────┴──────────┐
         │  Concat (feat + att) │  (3200-dim)
         └──────────┬──────────┘
                    │
         Residual MLP [1024→512→256]
         (GELU, Dropout, LayerNorm)
                    │
              Classification
             (Bug / Feature)
```

**7.3M parameters** — trains in ~18 min on a single GPU (Embold dataset, 407K samples).

## Datasets

| Dataset | Size | Source |
|---------|------|--------|
| Embold (GitHub Issues) | 407,799 | `embold_train.json`, `embold_test.json` |
| Siachos JIRA_0 | 814,323 | `bug-or-feature-cloned/datasets/jira_samples_0.csv` |
| Siachos JIRA_1 | — | `bug-or-feature-cloned/datasets/jira_samples_1.csv` |
| Siachos JIRA_2 | — | `bug-or-feature-cloned/datasets/jira_samples_2.csv` |

### Download Dataset Files

The Embold dataset files are too large for GitHub. Download them from Google Drive:

| File | Size | Link |
|------|------|------|
| `embold_train.json` | 162 MB | [Download](https://drive.google.com/your-link-here) |
| `embold_train_extra.json` | 186 MB | [Download](https://drive.google.com/your-link-here) |
| `embold_test.json` | — | [Download](https://drive.google.com/your-link-here) |

After downloading, place the files in the root directory of this repository.

## Results

### Embold Dataset (GitHub Issues)

| Model | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|----|
| **HAR-MLP (Proposed)** | **85.23%** | **0.8524** | **0.8522** | **0.8523** |
| DistilBERT (fine-tuned) | 87.25% | 0.8725 | 0.8724 | 0.8724 |
| BERT-base-uncased | 87.47% | 0.8748 | 0.8748 | 0.8747 |
| RoBERTa-base | 87.40% | 0.8745 | 0.8737 | 0.8739 |
| XLNet-base-cased | 87.18% | 0.8718 | 0.8718 | 0.8718 |

### Siachos JIRA_0 Dataset

| Model | Accuracy | F1 |
|-------|----------|----|
| **HAR-MLP (Proposed)** | **86.87%** | **0.8661** |
| GAT (best baseline) | 82.78% | — |
| FastText | 81.67% | — |
| MLP | 75.07% | — |

### Computational Efficiency

| Model | Parameters | Training Time | Inference |
|-------|-----------|---------------|-----------|
| **HAR-MLP (Proposed)** | **7.3M** | **~18 min** | **0.545 ms/sample** |
| DistilBERT | 66.9M | ~174 min | 3.573 ms/sample |
| BERT-base | 109.5M | ~342 min | 5.925 ms/sample |
| RoBERTa-base | 124.6M | ~409 min | 6.050 ms/sample |
| XLNet-base | 117.3M | ~594 min | 11.290 ms/sample |

HAR-MLP delivers competitive accuracy at **~9× fewer parameters** and **~10× faster inference** than DistilBERT.

## Notebooks

| Notebook | Description |
|----------|-------------|
| `ResidualAttentionProposedMLPModel.ipynb` | Main proposed model — Embold dataset |
| `JIRA0-HAR-MLP.ipynb` | HAR-MLP on Siachos JIRA_0 (814K samples) |
| `JIRA1-HAR-MLP.ipynb` | HAR-MLP on Siachos JIRA_1 |
| `JIRA2-HAR-MLP.ipynb` | HAR-MLP on Siachos JIRA_2 |
| `TransformerBaselines.ipynb` | Comparison: DistilBERT, BERT, RoBERTa, XLNet |
| `AblationStudy.ipynb` | Feature ablation experiments |

## Installation

### Requirements

- Python 3.9+
- CUDA-capable GPU recommended (tested on CUDA 12.x)

### Core Dependencies

```bash
pip install torch==2.3.1          # PyTorch (install CUDA version from pytorch.org)
pip install numpy==1.26.4
pip install pandas==2.2.2
pip install scikit-learn==1.5.0
pip install gensim==4.3.2          # Word2Vec
pip install scipy==1.12.0          # DCT features
pip install nltk==3.8.1
pip install matplotlib==3.9.0
pip install seaborn==0.13.2
```

### Additional (TransformerBaselines.ipynb only)

```bash
pip install transformers            # HuggingFace Transformers
```

### Install All at Once

```bash
pip install -r requirements.txt
```

> **Note:** For GPU support, install PyTorch separately from [pytorch.org](https://pytorch.org/get-started/locally/) before running `pip install -r requirements.txt`.

### NLTK Data

The notebooks automatically download required NLTK data on first run:
```python
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('punkt_tab')
```

## Quick Start

1. **Clone the repository and install dependencies:**
   ```bash
   git clone https://github.com/isilkarabeyaksakalli/HAR-MLP.git
   cd HAR-MLP
   pip install -r requirements.txt
   ```

2. **Open the main notebook:**
   ```bash
   jupyter notebook ResidualAttentionProposedMLPModel.ipynb
   ```

3. **Update the dataset path** in Cell 1:
   ```python
   DATA_PATH = "path/to/embold_train.json"
   ```

4. **Run all cells.** Training takes ~15–20 minutes on a modern GPU.

## Hyperparameters

| Parameter | Value |
|-----------|-------|
| Embedding dim | 128 |
| Max sequence length | 60 |
| DCT coefficients | 20 |
| MLP hidden dims | [1024, 512, 256] |
| Attention heads | 4 |
| Batch size | 128 |
| Learning rate | 2e-4 (max: 5e-4) |
| Optimizer | AdamW (weight_decay=1e-4) |
| Scheduler | OneCycleLR |
| Label smoothing | 0.1 |
| Mixup alpha | 0.2 |
| Dropout | 0.25 |
| Early stopping patience | 5 |

## Project Structure

```
HAR-MLP/
├── ResidualAttentionProposedMLPModel.ipynb   # Main proposed model
├── JIRA0-HAR-MLP.ipynb                       # JIRA_0 experiment
├── JIRA1-HAR-MLP.ipynb                       # JIRA_1 experiment
├── JIRA2-HAR-MLP.ipynb                       # JIRA_2 experiment
├── TransformerBaselines.ipynb                # Transformer comparisons
├── AblationStudy.ipynb                       # Feature ablation
├── embold_train.json                         # Training data (GitHub issues)
├── embold_test.json                          # Test data
├── embold_train_extra.json                   # Extra training data
├── transformer_baselines_results.csv         # Baseline results table
├── complexity_analysis.csv                   # Complexity comparison table
├── requirements.txt                          # Full dependency list
└── bug-or-feature-cloned/                    # Siachos et al. original repo
    └── datasets/
        ├── jira_samples_0.csv
        ├── jira_samples_1.csv
        └── jira_samples_2.csv
```
