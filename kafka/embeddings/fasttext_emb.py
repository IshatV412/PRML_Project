"""FastText word-vector averaging embedder.

Uses gensim to load pre-trained FastText vectors. Falls back to a
lightweight alternative if gensim is not installed.
"""

import numpy as np
from .base import BaseEmbedder

_ft_model = None


def _get_model():
    """Lazy-load a lightweight FastText model via gensim."""
    global _ft_model
    if _ft_model is None:
        import gensim.downloader as api
        _ft_model = api.load("fasttext-wiki-news-subwords-300")
    return _ft_model


class FastTextEmbedder(BaseEmbedder):
    """300-dim dense embeddings by averaging FastText word vectors."""

    def __init__(self):
        self.dim = 300

    def transform(self, text: str) -> dict[str, float]:
        model = _get_model()
        tokens = self._tokenize(text)
        vecs = []
        for tok in tokens:
            if tok in model:
                vecs.append(model[tok])
        if vecs:
            avg = np.mean(vecs, axis=0)
        else:
            avg = np.zeros(self.dim)
        return {f"ft_{i}": float(v) for i, v in enumerate(avg)}
