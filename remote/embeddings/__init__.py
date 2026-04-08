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
