import csv
from pathlib import Path
from collections import Counter
import numpy as np
import time
from confluent_kafka import Consumer
from config import get_consumer_config
import json
import sys

DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset"
TRAIN_CSV = DATASET_DIR / "train" / "train.csv"
TEST_CSV = DATASET_DIR / "test" / "test.csv"
TEST_LABELS_CSV = DATASET_DIR / "test" / "test_labels.csv"
TOPIC = ['hate_detection']
running = True


def msg_process(msg):
    print(msg.key().decode('utf-8'), msg.value().decode('utf-8'))


def consumer_init():
    conf = get_consumer_config()
    consumer = Consumer(conf)
    try:
        consumer.subscribe(TOPIC)

        while running:
            msg = consumer.poll(timeout=1.0)
            if msg is None: continue

            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    # End of partition event
                    sys.stderr.write('%% %s [%d] reached end at offset %d\n' %
                                     (msg.topic(), msg.partition(), msg.offset()))
                elif msg.error():
                    raise KafkaException(msg.error())
            else:
                msg_process(msg)
    finally:
        # Close down consumer to commit final offsets.
        consumer.close()


if __name__ == "__main__":
    consumer_init()