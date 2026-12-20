"""Turn text into vectors with a small open model on the CPU: free, with no daily limit."""
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL = "BAAI/bge-small-en-v1.5"
FOLDER = Path(__file__).parent.parent / "data" / "models"
if os.getenv("VERCEL"):  # only /tmp can be written there
    FOLDER = Path("/tmp/models")
QUESTION_PREFIX = "Represent this sentence for searching relevant passages: "  # this model expects it

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # the newer downloader stalled on a slow connection
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


@lru_cache(maxsize=1)
def _model():
    from fastembed import TextEmbedding

    return TextEmbedding(MODEL, cache_dir=str(FOLDER))


def embed(texts: list[str]) -> np.ndarray:
    return np.vstack(list(_model().embed(texts)))
