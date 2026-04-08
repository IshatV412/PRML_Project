"""N-gram (character and word) embedder."""

from .base import BaseEmbedder


class NgramEmbedder(BaseEmbedder):
    """Generates word bi-grams as features."""

    def __init__(self, word_n: int = 2):
        self.word_n = word_n

    def transform(self, text: str) -> dict[str, float]:
        tokens = self._tokenize(text)
        features: dict[str, float] = {}

        # Word n-grams
        for i in range(len(tokens) - self.word_n + 1):
            gram = "_".join(tokens[i : i + self.word_n])
            key = f"w_{gram}"
            features[key] = features.get(key, 0.0) + 1.0

        return features
