"""Embedding generators for text vectorization.

Each embedder exposes:
    - transform(text: str) -> dict[str, float]   (for river models)
    - transform_batch(texts: list[str]) -> list[dict[str, float]]
"""

from .bow import BoWEmbedder
from .tfidf import TfidfEmbedder
from .ngram import NgramEmbedder
from .hashing import HashingEmbedder
from .distilbert_emb import DistilBertEmbedder
from .fasttext_emb import FastTextEmbedder

EMBEDDERS = {
    "bow": BoWEmbedder,
    "tfidf": TfidfEmbedder,
    "ngram": NgramEmbedder,
    "hashing": HashingEmbedder,
    "distilbert": DistilBertEmbedder,
    "fasttext": FastTextEmbedder,
}
