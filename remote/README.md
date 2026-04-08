# Remote Training (DistilBERT + FastText)

Self-contained folder for running **DistilBERT** and **FastText** embeddings + ensemble
training on a remote server (GPU recommended for DistilBERT).

## What to SCP

You need to copy **two things** to the remote server:

1. **This `remote/` folder** — contains all code, models, and embeddings.
2. **The dataset CSVs** — three files from `dataset/`:
   - `dataset/train/train.csv`
   - `dataset/test/test.csv`
   - `dataset/test/test_labels.csv`

```bash
# From your local machine:
scp -r remote/ user@server:~/prml-remote/
scp dataset/train/train.csv user@server:~/prml-remote/
scp dataset/test/test.csv user@server:~/prml-remote/
scp dataset/test/test_labels.csv user@server:~/prml-remote/
```

## Setup on Remote Server

```bash
cd ~/prml-remote

# Create a venv (recommended)
python3 -m venv .venv && source .venv/bin/activate

# Install dependencies
pip install river matplotlib numpy sentence-transformers gensim
```

- **sentence-transformers** — needed for DistilBERT (`all-MiniLM-L6-v2`)
- **gensim** — needed for FastText (`fasttext-wiki-news-subwords-300`, ~1 GB download on first run)

## Usage

```bash
# Train + test with DistilBERT (default)
python run.py --embedding distilbert \
    --train-csv train.csv --test-csv test.csv --test-labels-csv test_labels.csv

# Train + test with FastText
python run.py --embedding fasttext \
    --train-csv train.csv --test-csv test.csv --test-labels-csv test_labels.csv

# Train + test with BOTH embeddings (sequentially)
python run.py --embedding all \
    --train-csv train.csv --test-csv test.csv --test-labels-csv test_labels.csv

# With sampling (e.g. 20% of training data)
python run.py --embedding all \
    --train-csv train.csv --test-csv test.csv --test-labels-csv test_labels.csv \
    --sample-pct 20

# Inference (after training)
python run.py --embedding distilbert --infer "you are an idiot"
python run.py --embedding fasttext --infer "you are an idiot"
```

## Output

- **Plots & metrics** → `outputs/` (rolling accuracy, per-label F1, confusion matrices, JSON)
- **Saved models** → `saved_model/ensemble_distilbert.pkl`, `saved_model/ensemble_fasttext.pkl`

## Getting Results Back

```bash
# Copy trained models back to local machine
scp user@server:~/prml-remote/saved_model/*.pkl saved_models/

# Copy plots & metrics
scp -r user@server:~/prml-remote/outputs/ remote_outputs/
```

Place the `.pkl` files in your local `saved_models/` directory to use them with
`kafka/cli.py --embedding distilbert` or `kafka/cli.py --embedding fasttext`.
