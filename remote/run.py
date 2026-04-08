#!/usr/bin/env python3
"""Self-contained DistilBERT + FastText training/inference for remote servers.

No Kafka dependency — reads CSVs directly.

Usage:
    # Train + test (single embedding)
    python run.py --embedding distilbert --train-csv train.csv --test-csv test.csv --test-labels-csv test_labels.csv

    # Train + test (both embeddings)
    python run.py --embedding all --train-csv train.csv --test-csv test.csv --test-labels-csv test_labels.csv

    # With sampling
    python run.py --embedding distilbert --train-csv train.csv --test-csv test.csv --test-labels-csv test_labels.csv --sample-pct 20

    # Inference (after training)
    python run.py --embedding distilbert --infer "you are an idiot"
"""

import argparse
import csv
import math
import random
import sys
from pathlib import Path

from embeddings import EMBEDDERS
from models.ensemble import MultiLabelEnsemble, LABELS
from models.metrics import MetricsTracker

OUTPUT_DIR = Path("outputs")
MODEL_DIR = Path("saved_model")


def _count_label_positives(train_csv: Path) -> dict[str, int]:
    """First pass: count positive samples per label."""
    counts = {l: 0 for l in LABELS}
    with open(train_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for l in LABELS:
                if int(row.get(l, 0)) == 1:
                    counts[l] += 1
    return counts


def _oversample_factor(y: dict[str, int], repeat: dict[str, int]) -> int:
    """Return how many times to repeat learn_one for this row.

    Uses the max repeat factor among the row's active labels.
    For negative rows, returns 1.
    """
    factors = [repeat[l] for l in LABELS if y[l] == 1]
    return max(factors) if factors else 1


def train(embedding_name: str, train_csv: Path, sample_pct: float = 100.0):
    print(f"\n{'#'*60}")
    print(f"  {embedding_name} — Training")
    print(f"{'#'*60}")

    # ── Pass 1: count per-label positives for oversampling ───────────
    label_counts = _count_label_positives(train_csv)
    max_count = max(label_counts.values())
    repeat = {l: max(1, round(max_count / c)) if c > 0 else 1
              for l, c in label_counts.items()}

    print(f"  Label counts : {label_counts}")
    print(f"  Repeat factors: {repeat}")

    # ── Pass 2: train ────────────────────────────────────────────────
    embedder = EMBEDDERS[embedding_name]()
    ensemble = MultiLabelEnsemble()
    tracker = MetricsTracker()

    with open(train_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        trained = 0
        pos_kept = 0
        neg_kept = 0
        for i, row in enumerate(reader):
            text = row.get("comment_text", "")
            y = {l: int(row.get(l, 0)) for l in LABELS}
            is_positive = any(v == 1 for v in y.values())

            # Stratified sampling: always keep positive rows,
            # only downsample negatives
            if sample_pct < 100.0 and not is_positive:
                if random.random() * 100 > sample_pct:
                    continue

            x = embedder.transform(text)

            # Prequential eval (once, before any oversampled learns)
            y_pred = ensemble.predict_one(x)
            tracker.update(y, y_pred)

            # Oversample rare classes by repeating learn_one
            n_repeat = _oversample_factor(y, repeat)
            for _ in range(n_repeat):
                ensemble.learn_one(x, y)

            trained += 1
            if is_positive:
                pos_kept += 1
            else:
                neg_kept += 1

            if trained % 1000 == 0:
                print(f"  Trained on {trained:,} / {i + 1:,} rows  (pos={pos_kept:,} neg={neg_kept:,}  acc={tracker.accuracy():.4f})")

    tracker.print_summary(f"{embedding_name} — train (prequential)")
    tracker.plot_rolling(OUTPUT_DIR, f"{embedding_name}_train")
    tracker.plot_per_label_f1(OUTPUT_DIR, f"{embedding_name}_train")
    tracker.save_json(OUTPUT_DIR, f"{embedding_name}_train")

    model_path = MODEL_DIR / f"ensemble_{embedding_name}.pkl"
    ensemble.save(model_path)

    return ensemble, embedder


def test(embedding_name: str, test_csv: Path, test_labels_csv: Path,
         ensemble: MultiLabelEnsemble, embedder):
    print(f"\n{'#'*60}")
    print(f"  {embedding_name} — Testing")
    print(f"{'#'*60}")

    # Load labels
    labels_map: dict[str, dict] = {}
    with open(test_labels_csv, newline="", encoding="utf-8") as lf:
        for row in csv.DictReader(lf):
            if row.get("toxic") == "-1":
                continue
            labels_map[row["id"]] = row

    tracker = MetricsTracker()

    with open(test_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        count = 0
        for row in reader:
            rid = row.get("id", "")
            if rid not in labels_map:
                continue
            labels = labels_map[rid]
            text = row.get("comment_text", "")
            y = {l: int(labels.get(l, 0)) for l in LABELS}
            x = embedder.transform(text)
            y_pred = ensemble.predict_one(x)
            tracker.update(y, y_pred)
            count += 1

            if count % 1000 == 0:
                print(f"  Tested {count:,} rows …")

    tracker.print_summary(f"{embedding_name} — test")
    tracker.plot_rolling(OUTPUT_DIR, f"{embedding_name}_test")
    tracker.plot_per_label_f1(OUTPUT_DIR, f"{embedding_name}_test")
    tracker.plot_confusion(OUTPUT_DIR, f"{embedding_name}_test")
    tracker.save_json(OUTPUT_DIR, f"{embedding_name}_test")


def infer(embedding_name: str, text: str):
    model_path = MODEL_DIR / f"ensemble_{embedding_name}.pkl"
    if not model_path.exists():
        print(f"Error: No saved model at {model_path}. Train first.")
        sys.exit(1)

    embedder = EMBEDDERS[embedding_name]()
    ensemble = MultiLabelEnsemble.from_file(model_path)
    x = embedder.transform(text)
    preds = ensemble.predict_one(x)
    probas = ensemble.predict_proba_one(x)

    print(f"\n  [{embedding_name}]")
    print(f"  Input : {text}")
    print(f"  {'─'*50}")
    flagged = []
    for label in LABELS:
        marker = "██" if preds[label] == 1 else "  "
        print(f"  {marker} {label:20s}  pred={preds[label]}  prob={probas[label]:.3f}")
        if preds[label] == 1:
            flagged.append(label)

    if flagged:
        print(f"\n  ⚠  Flagged: {', '.join(flagged)}")
    else:
        print(f"\n  ✔  Not toxic")
    print()


def run_single(embedding_name: str, args):
    if args.infer:
        infer(embedding_name, args.infer)
    elif args.train_csv:
        ensemble, embedder = train(embedding_name, args.train_csv, args.sample_pct)
        if args.test_csv and args.test_labels_csv:
            test(embedding_name, args.test_csv, args.test_labels_csv, ensemble, embedder)
    else:
        print(f"Nothing to do for {embedding_name}. Provide --train-csv or --infer.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DistilBERT + FastText ensemble — remote runner")
    parser.add_argument("--embedding", default="distilbert",
                        choices=list(EMBEDDERS.keys()) + ["all"],
                        help="Which embedding to use (default: distilbert)")
    parser.add_argument("--train-csv", type=Path, help="Path to train.csv")
    parser.add_argument("--test-csv", type=Path, help="Path to test.csv")
    parser.add_argument("--test-labels-csv", type=Path, help="Path to test_labels.csv")
    parser.add_argument("--sample-pct", type=float, default=100.0,
                        help="Percentage of training data to use (default: 100)")
    parser.add_argument("--infer", type=str, help="Run inference on a single sentence")
    args = parser.parse_args()

    if args.embedding == "all":
        for name in EMBEDDERS:
            run_single(name, args)
    else:
        run_single(args.embedding, args)
