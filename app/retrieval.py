"""Dependency-light retrieval: chunking + TF-IDF cosine similarity.

Deliberately implemented with the standard library only, so the project
runs anywhere and the retrieval logic is easy to explain in a demo.
Swap `TfidfIndex` for embeddings + a vector store later without changing
the API layer.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "to", "of", "in", "on",
    "for", "and", "or", "i", "my", "me", "how", "what", "when", "where",
    "do", "does", "can", "please", "it", "this", "that", "with", "at",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


@dataclass
class Chunk:
    source: str          # file name the chunk came from
    heading: str         # markdown heading it sits under
    text: str

    @property
    def citation(self) -> str:
        return f"{self.source} > {self.heading}"


def chunk_markdown(path: Path) -> list[Chunk]:
    """Split a markdown doc into one chunk per `##` section."""
    chunks: list[Chunk] = []
    heading = path.stem
    buffer: list[str] = []

    def flush() -> None:
        text = "\n".join(buffer).strip()
        if text:
            chunks.append(Chunk(source=path.name, heading=heading, text=text))

    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            flush()
            heading = line[3:].strip()
            buffer = []
        elif line.startswith("# "):
            continue  # document title, not content
        else:
            buffer.append(line)
    flush()
    return chunks


class TfidfIndex:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        doc_freq: Counter[str] = Counter()
        self._term_freqs: list[Counter[str]] = []
        for chunk in chunks:
            tf = Counter(tokenize(f"{chunk.heading} {chunk.text}"))
            self._term_freqs.append(tf)
            doc_freq.update(tf.keys())
        n = max(len(chunks), 1)
        self._idf = {
            term: math.log((n + 1) / (df + 1)) + 1.0
            for term, df in doc_freq.items()
        }
        self._vectors = [self._vectorize(tf) for tf in self._term_freqs]

    def _vectorize(self, tf: Counter[str]) -> dict[str, float]:
        vec = {t: (1 + math.log(c)) * self._idf.get(t, 1.0) for t, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query: str, top_k: int = 3) -> list[tuple[Chunk, float]]:
        q_vec = self._vectorize(Counter(tokenize(query)))
        scored = []
        for chunk, vec in zip(self.chunks, self._vectors):
            score = sum(q_vec[t] * vec.get(t, 0.0) for t in q_vec)
            if score > 0:
                scored.append((chunk, round(score, 4)))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


def build_index(data_dir: Path) -> TfidfIndex:
    chunks: list[Chunk] = []
    for path in sorted(data_dir.glob("*.md")):
        chunks.extend(chunk_markdown(path))
    if not chunks:
        raise ValueError(f"No markdown documents found in {data_dir}")
    return TfidfIndex(chunks)
