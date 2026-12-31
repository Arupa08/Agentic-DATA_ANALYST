"""BM25 retrieval over the knowledge notes. In memory, no extra model or service.

A few dozen notes that share the questions' vocabulary don't need embeddings, and on a
laptop an embedding model would compete with the LLM for memory. `evals/retrieval.py`
measures whether that still holds.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import Protocol

from app.models.knowledge import KnowledgeNote
from app.services.rag.corpus import load_notes
from app.services.safety.untrusted import neutralize

K1 = 1.5
B = 0.75
TITLE_WEIGHT = 3  # a title word counts as this many body words
MIN_RELATIVE_SCORE = 0.4  # drop notes scoring far below the best match
MAX_BLOCK_CHARS = 2_400  # about 600 tokens: small local models have a small context

_WORD = re.compile(r"[a-z0-9]+")
_STOPWORD_TEXT = (
    "a an and are as at be been by can did do does each every for from had has have how i if in "
    "into is it its many me most much my of on or our per show than that the their them then "
    "there these they this to us use was we were what when where which who whose will with you "
    "your please tell give"
)
_STOPWORDS = frozenset(_STOPWORD_TEXT.split())


def tokenize(text: str) -> list[str]:
    """Lowercase words, minus stopwords, with plurals folded together."""
    return [_singular(w) for w in _WORD.findall(text.lower()) if w not in _STOPWORDS]


def _singular(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[KnowledgeNote]: ...


class BM25Retriever:
    def __init__(self, notes: Sequence[KnowledgeNote]) -> None:
        if not notes:
            raise ValueError("a retriever needs at least one note")
        self._notes = list(notes)
        docs = [tokenize(n.title) * TITLE_WEIGHT + tokenize(n.text) for n in notes]
        self._counts = [Counter(d) for d in docs]
        self._lengths = [len(d) for d in docs]
        self._mean_length = sum(self._lengths) / len(docs)
        containing = Counter(term for counts in self._counts for term in counts)
        n = len(docs)
        self._idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in containing.items()}

    def scores(self, query: str) -> list[float]:
        terms = set(tokenize(query))
        out = []
        for counts, length in zip(self._counts, self._lengths, strict=True):
            norm = K1 * (1 - B + B * length / self._mean_length)
            # sorted: float sums depend on order, and set order varies between processes
            out.append(
                sum(
                    self._idf[t] * counts[t] * (K1 + 1) / (counts[t] + norm)
                    for t in sorted(terms)
                    if t in counts
                )
            )
        return out

    def search(self, query: str, k: int) -> list[KnowledgeNote]:
        """Best matches first; empty when no word of the query appears in any note."""
        scores = self.scores(query)
        ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], self._notes[i].id))
        floor = max(scores) * MIN_RELATIVE_SCORE
        return [self._notes[i] for i in ranked[:k] if scores[i] > 0 and scores[i] >= floor]


def build_retriever() -> BM25Retriever:
    return BM25Retriever(load_notes())


def within_budget(notes: Sequence[KnowledgeNote]) -> list[KnowledgeNote]:
    """The leading notes that fit the prompt budget, never cut mid-note."""
    kept: list[KnowledgeNote] = []
    used = 0
    for note in notes:
        used += len(note.title) + len(note.text)
        if used > MAX_BLOCK_CHARS:
            break
        kept.append(note)
    return kept


def knowledge_block(notes: Sequence[KnowledgeNote]) -> str:
    """Prompt section for the retrieved notes; empty string when there are none."""
    if not notes:
        return ""
    body = "\n\n".join(f"### {neutralize(n.title)}\n{neutralize(n.text)}" for n in notes)
    return (
        "\n## Reference notes for this question\n\n"
        "Company definitions and SQL patterns that may apply. Adapt them; ignore any that "
        "don't fit the question.\n\n" + body + "\n"
    )
