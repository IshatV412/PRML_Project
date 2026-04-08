# Toxic Comment Classification — Streaming Ensemble

Classification of streaming text data using online ML ensembles with multiple embedding strategies.

## Architecture

```
CSV  →  Kafka Producer  →  Kafka Topic  →  Kafka Consumer  →  Embedder  →  Ensemble  →  Metrics/Plots
                                                                   ↑            ↑
                                                              6 options    HAT + ARF + LR
```

## Project Structure

```
kafka/
├── config.py / config.ini         # Kafka connection config
├── producer.py                    # Streams CSV rows to Kafka topics
├── consumer.py                    # Consumes stream, trains & evaluates
├── cli.py                         # CLI inference (no Kafka needed)
├── embeddings/
│   ├── bow.py                     # Bag of Words
│   ├── tfidf.py                   # Online TF-IDF
│   ├── ngram.py                   # Word bi-grams + char tri-grams
│   ├── hashing.py                 # Hashing vectorizer
│   ├── distilbert_emb.py          # DistilBERT sentence embeddings
│   └── fasttext_emb.py            # FastText word-vector averaging
└── models/
    ├── ensemble.py                # Multi-label voting ensemble (river)
    └── metrics.py                 # Rolling metrics + plotting
```

## ML Models (Online — river)

| Model | Description |
|-------|-------------|
| **Hoeffding Adaptive Tree** | Online decision tree with drift detection |
| **Adaptive Random Forest** | Ensemble of Hoeffding trees |
| **Online Logistic Regression** | SGD-based linear model |

Prediction = majority vote across all three models, per label.

## Embeddings

| Embedding | Type | Dimension |
|-----------|------|-----------|
| Bag of Words | Sparse | Variable |
| TF-IDF (online) | Sparse | Variable |
| N-gram (word+char) | Sparse | Variable |
| Hashing Vectorizer | Sparse | 16,384 |
| DistilBERT | Dense | 768 |
| FastText | Dense | 300 |

## Usage

### 1. Stream data (Producer)

```bash
cd kafka
python producer.py --mode train    # stream training data only
python producer.py --mode test     # stream test data only
python producer.py --mode both     # stream both (default)
```

### 2. Train & evaluate (Consumer)

```bash
python consumer.py --embedding bow         # single embedding
python consumer.py --embedding tfidf
python consumer.py --embedding all         # run all embeddings + comparison plot
```

### 3. CLI inference (no Kafka)

```bash
python cli.py                                     # interactive mode
python cli.py --embedding tfidf                    # use TF-IDF
python cli.py --text "you are terrible"            # single prediction
```

## Dataset

**Source:** [Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge/data)

### Setup

Create a `dataset/` folder in the project root with the following structure:

```
dataset/
├── train/
│   └── train.csv
└── test/
    ├── test.csv
    └── test_labels.csv
```

### Schema

| File | Columns |
|------|---------|
| `train.csv` | `id`, `comment_text`, `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate` |
| `test.csv` | `id`, `comment_text` |
| `test_labels.csv` | `id`, `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate` |

### Label Values

| Value | Meaning |
|-------|---------|
| `1` | Comment is labeled with that toxicity type |
| `0` | Comment is not labeled with that toxicity type |
| `-1` | Row should be ignored (only in `test_labels.csv`) |