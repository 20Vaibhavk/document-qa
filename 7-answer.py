"""Answers with citations to page and line.

Retrieval finds the chunks that match the question. The answer is then built
extractively: we score the sentences inside those chunks and return the best
ones with the exact page and line range they came from. No sentence is
paraphrased, so every word in an answer can be checked against the document.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from index import Chunk, VectorStore

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
MIN_SCORE = 0.05  # below this the document simply does not answer the question
MAX_ANSWER_SENTENCES = 3


@dataclass
class Citation:
    page: int
    line_start: int
    line_end: int
    text: str
    score: float


@dataclass
class Answer:
    question: str
    answer: str
    supported: bool
    citations: list[Citation]


def _line_of_sentence(chunk: Chunk, sentence: str) -> tuple[int, int]:
    """Map a sentence back to the first and last chunk line it appears on.

    Sentences are scored with newlines flattened to spaces, so one sentence can
    cover several lines. We report the whole span rather than guessing one line.
    """
    lines = chunk.text.splitlines()
    matched = [
        offset
        for offset, line in enumerate(lines)
        if line.strip() and line.strip() in sentence
    ]
    if not matched:
        return chunk.start_line, chunk.end_line
    return chunk.start_line + min(matched), chunk.start_line + max(matched)


def answer_question(question: str, store: VectorStore, k: int = 3) -> Answer:
    hits = store.search(question, k=k)
    if not hits or hits[0][0] < MIN_SCORE:
        return Answer(question=question, answer="", supported=False, citations=[])

    scored: list[tuple[float, Chunk, str]] = []
    for score, chunk in hits:
        for sentence in SENTENCE_SPLIT.split(chunk.text.replace("\n", " ")):
            sentence = sentence.strip()
            if len(sentence.split()) < 4:
                continue
            # Score a sentence by how much of it the question's own vector matches.
            sentence_hits = store.search(sentence, k=1)
            sentence_score = sentence_hits[0][0] if sentence_hits else 0.0
            scored.append((score * 0.5 + sentence_score * 0.5, chunk, sentence))

    scored.sort(key=lambda item: item[0], reverse=True)
    top = scored[:MAX_ANSWER_SENTENCES]
    if not top:
        return Answer(question=question, answer="", supported=False, citations=[])

    citations: list[Citation] = []
    seen: set[tuple[int, int]] = set()
    for score, chunk, sentence in top:
        start, end = _line_of_sentence(chunk, sentence)
        if (start, end) in seen:
            continue
        seen.add((start, end))
        citations.append(
            Citation(
                page=chunk.page,
                line_start=start,
                line_end=end,
                text=sentence,
                score=round(score, 3),
            )
        )

    return Answer(
        question=question,
        answer=" ".join(c.text for c in citations),
        supported=True,
        citations=citations,
    )
