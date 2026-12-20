"""Keyword search (BM25): finds exact words, names and numbers that meaning-based search can miss."""
import math
import re
from collections import Counter, defaultdict

import numpy as np

STOPWORDS = set(
    "a an and are as at be been but by did do does for from had has have how if in into is it its of on or "
    "that the their this to was were what when where which who why will with".split()
)


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+(?:[.,][0-9]+)*", text.lower())
    return [word for word in words if word not in STOPWORDS]


class KeywordIndex:
    """A word scores higher when it is rare overall and frequent in a short chunk."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        counts = [Counter(tokenize(text)) for text in texts]
        lengths = np.array([sum(count.values()) for count in counts], dtype=np.float32)
        length_penalty = k1 * (1 - b + b * lengths / max(lengths.mean(), 1))

        chunks_with = defaultdict(list)
        for position, count in enumerate(counts):
            for word, times in count.items():
                chunks_with[word].append((position, times))

        self.size = len(texts)
        self.weights = {}  # word -> (chunk positions, score of the word in each)
        for word, found in chunks_with.items():
            positions = np.array([position for position, _ in found])
            times = np.array([times for _, times in found], dtype=np.float32)
            rarity = math.log(1 + (self.size - len(found) + 0.5) / (len(found) + 0.5))
            self.weights[word] = (
                positions,
                rarity * times * (k1 + 1) / (times + length_penalty[positions]),
            )

    def scores(self, query: str) -> np.ndarray:
        total = np.zeros(self.size, dtype=np.float32)
        for word in set(tokenize(query)):
            if word in self.weights:
                positions, weights = self.weights[word]
                total[positions] += weights
        return total
