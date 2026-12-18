"""Corpus loading and chunking."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

_TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    [
        "a", "an", "the", "is", "are", "was", "were", "be",
        "been", "being", "what", "which", "who", "whom", "how", "why",
        "when", "where", "does", "do", "did", "can", "could", "should",
        "would", "of", "in", "on", "at", "to", "for", "with",
        "by", "from", "and", "or", "not", "it", "its", "this",
        "that", "these", "those", "i", "you", "he", "she", "we",
        "they", "me", "my", "your", "as", "if", "then", "than",
        "so", "such", "into", "about", "between",
    ]
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, stopwords removed."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


@dataclass(frozen=True)
class Chunk:
    """One retrievable unit of evidence."""

    chunk_id: str
    doc_id: str
    title: str
    text: str


@dataclass(frozen=True)
class Document:
    """A source document before chunking."""

    doc_id: str
    title: str
    text: str


def chunk_document(doc: Document, max_chars: int = 600) -> list[Chunk]:
    """Split a document into paragraph/sentence chunks of <= ``max_chars``."""
    pieces: list[str] = []
    current = ""
    for sentence in re.split(r"(?<=[.!?])\s+", doc.text.strip()):
        if current and len(current) + len(sentence) + 1 > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return [
        Chunk(chunk_id=f"{doc.doc_id}#{i}", doc_id=doc.doc_id, title=doc.title, text=p)
        for i, p in enumerate(pieces)
    ]


def load_corpus(path: str | Path) -> list[Chunk]:
    """Load a JSON corpus (list of {id, title, text}) and chunk it."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    chunks: list[Chunk] = []
    for item in raw:
        doc = Document(doc_id=item["id"], title=item.get("title", item["id"]), text=item["text"])
        chunks.extend(chunk_document(doc))
    return chunks
