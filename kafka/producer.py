import csv
from pathlib import Path
from collections import Counter
import numpy as np
import time
from confluent_kafka import Producer
from config import get_producer_config
import json

DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset"
TRAIN_CSV = DATASET_DIR / "train" / "train.csv"
TEST_CSV = DATASET_DIR / "test" / "test.csv"
TEST_LABELS_CSV = DATASET_DIR / "test" / "test_labels.csv"
TOPIC = "hate_detection"


def acked(err, msg):
    if err is not None:
        print("Failed to deliver message: %s: %s" % (str(msg), str(err)))
    else:
        print("Message produced: %s" % (str(msg)))


def produce_kafka(csv_path: Path):

    conf = get_producer_config()
    producer = Producer(conf)

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames
        rows = list(reader)

    time_delay = np.random.randint(0.5, 1.5, size=len(rows))

    for i, row in enumerate(rows):
        # text = row.get("comment_text", "")
        # msg = {
        #     header[0]: row[0],

        # }
        # preview = (text[:80] + "…") if len(text) > 80 else text
        # display = {k: (preview if k == "comment_text" else v) for k, v in row.items()}
        # print(f"  [{i}] {display}")
        time.sleep(time_delay[i])
        byte_row = json.dumps(row).encode('utf-8')
        producer.produce(TOPIC, key="message", value=byte_row, callback=acked)

        producer.poll(1)

if __name__=="__main__":
    produce_kafka(TRAIN_CSV)