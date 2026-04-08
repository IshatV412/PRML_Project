"""DistilBERT sentence embedding via sentence-transformers (GPU-friendly)."""

from .base import BaseEmbedder

_model = None


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("distilbert-base-nli-mean-tokens")
    return _model


class DistilBertEmbedder(BaseEmbedder):
    """768-dim dense embeddings from DistilBERT via sentence-transformers."""

    def transform(self, text: str) -> dict[str, float]:
        model = _get_model()
        vec = model.encode(text, show_progress_bar=False)
        return {f"d_{i}": float(v) for i, v in enumerate(vec)}

    def transform_batch(self, texts: list[str]) -> list[dict[str, float]]:
        model = _get_model()
        vecs = model.encode(texts, show_progress_bar=False, batch_size=64)
        return [
            {f"d_{i}": float(v) for i, v in enumerate(vec)}
            for vec in vecs
        ]
