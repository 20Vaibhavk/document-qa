"""Chunking, vectors and a small on-disk vector store.

The vectors here are TF-IDF weights rather than neural embeddings. That keeps
the project runnable offline with no API key and no model download, and the
store below is written against a plain "text -> vector" interface, so swapping
in sentence-transformers means replacing one class (see README, Limitations).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ocr import PageText

CHUNK_LINES = 6
CHUNK_OVERLAP = 1  # lines repeated between neighbouring chunks


@dataclass(frozen=True)
class Chunk:
    """A slice of one page, addressable by page and line range."""

    chunk_id: int
    page: int
    start_line: int  # 1-based, inclusive
    end_line: int  # 1-based, inclusive
    text: str


def chunk_pages(
    pages: list[PageText],
    chunk_lines: int = CHUNK_LINES,
    overlap: int = CHUNK_OVERLAP,
) -> list[Chunk]:
    """Split pages into overlapping line windows, skipping blank chunks."""
    if chunk_lines < 1:
        raise ValueError("chunk_lines must be >= 1")
    if not 0 <= overlap < chunk_lines:
        raise ValueError("overlap must be >= 0 and smaller than chunk_lines")

    chunks: list[Chunk] = []
    step = chunk_lines - overlap
    for page in pages:
        lines = page.lines
        for start in range(0, len(lines), step):
            window = lines[start : start + chunk_lines]
            text = "\n".join(window).strip()
            if not text:
                continue
            chunks.append(
                Chunk(
                    chunk_id=len(chunks),
                    page=page.page,
                    start_line=start + 1,
                    end_line=start + len(window),
                    text=text,
                )
            )
    return chunks


class VectorStore:
    """TF-IDF vectors over chunks, with cosine search and disk persistence."""

    def __init__(self) -> None:
        self._vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True
        )
        self._matrix = None
        self._chunks: list[Chunk] = []

    def build(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("cannot build an index with no chunks")
        self._chunks = list(chunks)
        self._matrix = self._vectorizer.fit_transform([c.text for c in chunks])

    def search(self, query: str, k: int = 3) -> list[tuple[float, Chunk]]:
        if self._matrix is None:
            raise RuntimeError("index is empty; call build() first")
        if not query.strip():
            return []
        query_vector = self._vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self._matrix)[0]
        best = np.argsort(scores)[::-1][:k]
        return [(float(scores[i]), self._chunks[i]) for i in best if scores[i] > 0]

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        joblib.dump(
            {"vectorizer": self._vectorizer, "matrix": self._matrix, "chunks": self._chunks},
            path,
        )

    @classmethod
    def load(cls, path: str) -> "VectorStore":
        state = joblib.load(path)
        store = cls()
        store._vectorizer = state["vectorizer"]
        store._matrix = state["matrix"]
        store._chunks = state["chunks"]
        return store
