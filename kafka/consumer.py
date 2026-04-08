"""Kafka consumer — trains and evaluates the ensemble on streamed data.

Usage:
    python consumer.py --embedding bow       # use bag-of-words
    python consumer.py --embedding tfidf     # use online TF-IDF
    python consumer.py --embedding all       # run ALL embeddings sequentially
"""

import argparse
import json
import sys
from pathlib import Path

from confluent_kafka import Consumer, KafkaError, KafkaException
from config import get_consumer_config

# Ensure parent package is importable when running as script
sys.path.insert(0, str(Path(__file__).resolve().parent))

from embeddings import EMBEDDERS
from models.ensemble import MultiLabelEnsemble, LABELS
from models.metrics import MetricsTracker, plot_embedding_comparison

TRAIN_TOPIC = "hate_detection_train"
TEST_TOPIC = "hate_detection_test"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
MODEL_DIR = Path(__file__).resolve().parent.parent / "saved_models"
SAMPLE_PCT = 100.0  # overridden by --sample-pct flag

# Oversampling repeat factors per label (computed from Jigsaw train.csv)
# Target = max positive count (toxic=15294).  Rare classes are repeated more.
LABEL_REPEAT = {
    "toxic": 1,
    "severe_toxic": 10,
    "obscene": 2,
    "threat": 32,
    "insult": 2,
    "identity_hate": 11,
}


def _oversample_factor(y: dict[str, int]) -> int:
    """Max repeat factor among active labels; 1 for negative rows."""
    factors = [LABEL_REPEAT[l] for l in LABELS if y.get(l) == 1]
    return max(factors) if factors else 1


def _consume_topic(topic: str, handler, group_suffix: str = "",
                   timeout_no_msg: int = 10):
    """Generic consume loop. Calls handler(row_dict) for each message.
    Stops after *timeout_no_msg* seconds with no new messages.
    """
    import time
    run_id = int(time.time())
    conf = get_consumer_config(
        group_id=f"hatedetection_{topic}_{group_suffix}_{run_id}"
    )
    conf["auto.offset.reset"] = "earliest"
    consumer = Consumer(conf)
    consumer.subscribe([topic])

    import time
    last_msg_time = time.time()
    count = 0

    try:
        while True:
            msg = consumer.poll(timeout=1.0)
            if msg is None:
                if time.time() - last_msg_time > timeout_no_msg:
                    print(f"  No messages for {timeout_no_msg}s — stopping.")
                    break
                continue

            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    continue
                raise KafkaException(msg.error())

            last_msg_time = time.time()
            row = json.loads(msg.value().decode("utf-8"))
            handler(row)
            count += 1

            if count % 5000 == 0:
                print(f"  [{topic}] Consumed {count:,} messages …")

        consumer.commit()
    finally:
        consumer.close()

    print(f"✔ [{topic}] Consumed {count:,} messages total.")
    return count


def run_pipeline(embedding_name: str):
    """Full train → test pipeline for one embedding type."""
    print(f"\n{'#'*60}")
    print(f"  Embedding: {embedding_name}")
    print(f"{'#'*60}")

    embedder = EMBEDDERS[embedding_name]()
    ensemble = MultiLabelEnsemble()
    train_tracker = MetricsTracker()
    test_tracker = MetricsTracker()

    # ── TRAIN ────────────────────────────────────────────────────────
    print("\n[1/2] Training phase …")
    train_count = 0

    def train_handler(row: dict):
        nonlocal train_count
        import random

        text = row.get("comment_text", "")
        y = {l: int(row.get(l, 0)) for l in LABELS}
        is_positive = any(v == 1 for v in y.values())

        # Stratified sampling: always keep positive rows,
        # only downsample negatives
        if SAMPLE_PCT < 100.0 and not is_positive:
            if random.random() * 100 > SAMPLE_PCT:
                return

        x = embedder.transform(text)

        # Test-then-train (prequential evaluation)
        y_pred = ensemble.predict_one(x)
        train_tracker.update(y, y_pred)

        # Oversample rare classes by repeating learn_one
        n_repeat = _oversample_factor(y)
        for _ in range(n_repeat):
            ensemble.learn_one(x, y)
        train_count += 1

    _consume_topic(TRAIN_TOPIC, train_handler, group_suffix=embedding_name)

    train_tracker.print_summary(f"{embedding_name} — train (prequential)")
    tag = f"{embedding_name}_train"
    train_tracker.plot_rolling(OUTPUT_DIR, tag)
    train_tracker.plot_per_label_f1(OUTPUT_DIR, tag)
    train_tracker.save_json(OUTPUT_DIR, tag)

    # Save trained model
    ensemble.save(MODEL_DIR / f"ensemble_{embedding_name}.pkl")

    # ── TEST ─────────────────────────────────────────────────────────
    print("\n[2/2] Testing phase …")

    def test_handler(row: dict):
        text = row.get("comment_text", "")
        y = {l: int(row.get(l, 0)) for l in LABELS}
        x = embedder.transform(text)
        y_pred = ensemble.predict_one(x)
        test_tracker.update(y, y_pred)

    _consume_topic(TEST_TOPIC, test_handler, group_suffix=f"{embedding_name}_test")

    test_tracker.print_summary(f"{embedding_name} — test")
    tag = f"{embedding_name}_test"
    test_tracker.plot_rolling(OUTPUT_DIR, tag)
    test_tracker.plot_per_label_f1(OUTPUT_DIR, tag)
    test_tracker.plot_confusion(OUTPUT_DIR, tag)
    test_tracker.save_json(OUTPUT_DIR, tag)

    return test_tracker


def run_all_pipelines(skip: list[str] | None = None):
    """Train and test ALL embeddings in a single pass over the stream.

    Consumes each topic only once and feeds every embedding/ensemble
    simultaneously, so data doesn't need to be re-produced.
    """
    skip = set(skip or [])
    active = {k: v for k, v in EMBEDDERS.items() if k not in skip}

    if skip:
        print(f"\nSkipping: {', '.join(skip)}")

    print(f"\n{'#'*60}")
    print(f"  Running embeddings: {', '.join(active.keys())}")
    print(f"{'#'*60}")

    # Build one embedder + ensemble + tracker per embedding type
    pipelines: dict[str, dict] = {}
    for name, EmbCls in active.items():
        pipelines[name] = {
            "embedder": EmbCls(),
            "ensemble": MultiLabelEnsemble(),
            "train_tracker": MetricsTracker(),
            "test_tracker": MetricsTracker(),
        }

    # ── TRAIN (single consume, feed all) ─────────────────────────────
    print("\n[1/2] Training phase (all embeddings) …")

    def train_handler_all(row: dict):
        import random

        text = row.get("comment_text", "")
        y = {l: int(row.get(l, 0)) for l in LABELS}
        is_positive = any(v == 1 for v in y.values())

        # Stratified sampling: always keep positive rows,
        # only downsample negatives
        if SAMPLE_PCT < 100.0 and not is_positive:
            if random.random() * 100 > SAMPLE_PCT:
                return

        n_repeat = _oversample_factor(y)
        for name, p in pipelines.items():
            x = p["embedder"].transform(text)
            y_pred = p["ensemble"].predict_one(x)
            p["train_tracker"].update(y, y_pred)
            for _ in range(n_repeat):
                p["ensemble"].learn_one(x, y)

    _consume_topic(TRAIN_TOPIC, train_handler_all, group_suffix="all_train")

    for name, p in pipelines.items():
        p["train_tracker"].print_summary(f"{name} — train (prequential)")
        tag = f"{name}_train"
        p["train_tracker"].plot_rolling(OUTPUT_DIR, tag)
        p["train_tracker"].plot_per_label_f1(OUTPUT_DIR, tag)
        p["train_tracker"].save_json(OUTPUT_DIR, tag)
        p["ensemble"].save(MODEL_DIR / f"ensemble_{name}.pkl")

    # ── TEST (single consume, feed all) ──────────────────────────────
    print("\n[2/2] Testing phase (all embeddings) …")

    def test_handler_all(row: dict):
        text = row.get("comment_text", "")
        y = {l: int(row.get(l, 0)) for l in LABELS}
        for name, p in pipelines.items():
            x = p["embedder"].transform(text)
            y_pred = p["ensemble"].predict_one(x)
            p["test_tracker"].update(y, y_pred)

    _consume_topic(TEST_TOPIC, test_handler_all, group_suffix="all_test")

    all_trackers: dict[str, MetricsTracker] = {}
    for name, p in pipelines.items():
        p["test_tracker"].print_summary(f"{name} — test")
        tag = f"{name}_test"
        p["test_tracker"].plot_rolling(OUTPUT_DIR, tag)
        p["test_tracker"].plot_per_label_f1(OUTPUT_DIR, tag)
        p["test_tracker"].plot_confusion(OUTPUT_DIR, tag)
        p["test_tracker"].save_json(OUTPUT_DIR, tag)
        all_trackers[name] = p["test_tracker"]

    plot_embedding_comparison(all_trackers, OUTPUT_DIR)
    print("\n✔ All embeddings trained and evaluated.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Consume Kafka stream, train & evaluate ensemble")
    parser.add_argument("--embedding", default="bow",
                        choices=list(EMBEDDERS.keys()) + ["all"],
                        help="Which embedding to use (default: bow)")
    parser.add_argument("--sample-pct", type=float, default=100.0,
                        help="Percentage of training data to use, e.g. 20 for 20%% (default: 100)")
    parser.add_argument("--skip", nargs="+", default=[],
                        choices=list(EMBEDDERS.keys()),
                        help="Embeddings to skip when using --embedding all (e.g. --skip distilbert fasttext)")
    args = parser.parse_args()

    SAMPLE_PCT = max(1.0, min(100.0, args.sample_pct))

    if args.embedding == "all":
        run_all_pipelines(skip=args.skip)
    else:
        run_pipeline(args.embedding)