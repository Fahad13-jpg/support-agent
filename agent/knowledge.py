"""One business's help articles, searched by meaning and by keyword.

Each business has its own object holding only its own articles. There is no shared index
with a filter that someone could forget, so one client can never see another's content.
"""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from agent.embed import MODEL, QUESTION_PREFIX
from agent.keyword import KeywordIndex

Embed = Callable[[list[str]], np.ndarray]


@dataclass(frozen=True)
class Section:
    article: str
    heading: str
    text: str

    @property
    def name(self) -> str:
        return f"{self.article}: {self.heading}"


def split_article(markdown: str) -> list[Section]:
    """One section per '## ' heading: each already covers a single topic."""
    title, *parts = markdown.split("\n## ")
    article = title.strip().lstrip("# ").splitlines()[0]
    sections = []
    for part in parts:
        heading, _, text = part.partition("\n")
        sections.append(Section(article, heading.strip(), text.strip()))
    return sections


class Knowledge:
    def __init__(self, sections: list[Section], vectors: np.ndarray, embed: Embed):
        self.sections = sections
        self.vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        self.embed = embed
        self.keywords = KeywordIndex([f"{s.name}\n{s.text}" for s in sections])

    def search(self, query: str, k: int = 4) -> list[Section]:
        meaning = self.vectors @ self.embed([QUESTION_PREFIX + query])[0]
        points = np.zeros(len(self.sections))
        for scores in (meaning, self.keywords.scores(query)):
            for rank, position in enumerate(np.argsort(-scores, kind="stable"), start=1):
                if scores[position] > 0:
                    points[position] += 1 / (60 + rank)
        return [self.sections[i] for i in np.argsort(-points, kind="stable")[:k]]


def load_knowledge(folder: Path, embed: Embed) -> Knowledge:
    """Read the articles, and embed them only when their text has changed."""
    sections = [
        section
        for file in sorted((folder / "docs").glob("*.md"))
        for section in split_article(file.read_text(encoding="utf-8"))
    ]
    texts = [f"{s.name}\n{s.text}" for s in sections]
    version = hashlib.sha256(json.dumps([MODEL, texts]).encode()).hexdigest()
    saved = folder / "vectors.npz"
    if saved.exists():
        data = np.load(saved)
        if str(data["version"]) == version:
            return Knowledge(sections, data["vectors"], embed)
    vectors = embed(texts)
    np.savez(saved, vectors=vectors, version=version)
    return Knowledge(sections, vectors, embed)
