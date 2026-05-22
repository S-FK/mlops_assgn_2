# DistilBERT Goodreads Genre Classifier

**CSL-7040 | MLOps Assignment 2 | IIT Jodhpur PGD AI Programme**

Fine-tuning DistilBERT on the [UCSD Goodreads Book Graph](https://mengtingwan.github.io/data/goodreads.html) dataset to classify book reviews into one of **8 literary genres**. The full MLOps workflow — data pipeline, experiment tracking (W&B), and model publishing (HuggingFace Hub) — is implemented as clean, modular Python scripts that can be reproduced by anyone.

---

## Project Structure

```
.
├── data.py          # Data loading, sampling, train/test split, tokenisation
├── train.py         # Model loading, Trainer setup, W&B tracking, training loop
├── eval.py          # Evaluation, metrics, W&B Artifact upload, HF Hub push
├── utils.py         # Shared helpers: label maps, Dataset class, compute_metrics
├── requirements.txt # All Python dependencies
└── README.md
```

---

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/S-FK/mlops_assgn_2.git
cd mlops_assgn_2
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
source venv/bin/activate          # macOS / Linux
# venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set credentials as environment variables

```bash
export WANDB_API_KEY=your_wandb_key
export HF_TOKEN=your_huggingface_token
```

---

## Running the Pipeline

> **Tip:** Use Google Colab (free GPU) for training. The device (CUDA / MPS / CPU) is auto-detected — no flags needed.

### Step 1 — Train

```bash
python train.py
```

Optional flags:

| Flag | Default | Description |
|------|---------|-------------|
| `--epochs` | `3` | Number of training epochs |
| `--batch-size` | `16` | Per-device training batch size |
| `--lr` | `3e-5` | Learning rate |
| `--n-per-genre` | `1000` | Reviews used per genre |
| `--wandb-project` | `mlops-assignment2` | W&B project name |
| `--wandb-run` | `distilbert-run-1` | W&B run name |

### Step 2 — Evaluate & Publish

```bash
python eval.py --hf-repo YOUR_HF_USERNAME/distilbert-goodreads-genres
```

This will:
- Run evaluation on the held-out test set
- Print and log Accuracy, F1, and Loss to W&B
- Save `eval_report.json` and upload it as a W&B Artifact
- Push the model and tokenizer to Hugging Face Hub

---

## Results

| Metric | Score |
|--------|-------|
| Accuracy | 0.6494 |
| Weighted F1 | 0.6509 |
| Eval Loss | 1.0163 |

> Fine-tuned run: 3 epochs, batch size 16, lr 3e-5, 800 train / 200 test per genre.

---

## Model & Experiment Links

- **Hugging Face Model:** https://huggingface.co/fahadkamraan/distilbert-goodreads-genres
- **W&B Project Dashboard:** https://wandb.ai/fahadkamraan_sfk/mlops-assignment2

---

## Genres Classified

`poetry` · `children` · `comics_graphic` · `fantasy_paranormal` · `history_biography` · `mystery_thriller_crime` · `romance` · `young_adult`

---

## Dataset

UCSD Book Graph — Goodreads Reviews by Genre
Source: https://mengtingwan.github.io/data/goodreads.html
License: For academic research use.
