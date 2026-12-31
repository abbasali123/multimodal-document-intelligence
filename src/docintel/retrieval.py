"""ColPali-style page retrieval: multi-vector pages scored by late interaction (MaxSim).

ColPali embeds a page image as a grid of patch vectors and a query as one vector per token, then
scores `sum over query tokens of max over page patches of cosine(q, p)`. That needs a vision model
and a GPU. This module keeps the same scoring and index layout but takes the "patches" from the OCR
layout: every text region of the page (a line, or a chunk of a long line) gets its own vector. The
encoder is an interface, so a real ColPali encoder can replace the OCR-region one.

Because the index is built from the *redacted* region text, personal data never enters the vectors.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .ocr import Box, OcrPage

STOP = {
    "the",
    "a",
    "an",
    "of",
    "to",
    "for",
    "and",
    "or",
    "in",
    "on",
    "at",
    "is",
    "are",
    "was",
    "were",
    "what",
    "which",
    "who",
    "how",
    "much",
    "many",
    "do",
    "does",
    "did",
    "with",
    "from",
    "by",
    "me",
    "show",
    "find",
    "get",
    "give",
    "please",
    "i",
    "my",
    "that",
    "this",
    "it",
    "all",
}


class Embedder(Protocol):
    name: str
    dim: int

    async def embed(self, texts: list[str]) -> np.ndarray: ...


class HashEmbedder:
    """Deterministic lexical embedder (hashed character n-grams). Offline stand-in for a model."""

    name = "hashed-ngrams"

    def __init__(self, dim: int = 384):
        self.dim = dim

    async def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            s = f" {re.sub(r'[^a-z0-9]+', ' ', t.lower()).strip()} "
            grams = [s[j : j + n] for n in (3, 4) for j in range(max(0, len(s) - n + 1))]
            for g in grams:
                h = int.from_bytes(hashlib.blake2b(g.encode(), digest_size=4).digest(), "little")
                out[i, h % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)


class OpenAIEmbedder:
    def __init__(
        self, api_key: str, model: str = "text-embedding-3-small", client=None, dim: int = 1536
    ):
        if client is None:
            from openai import AsyncOpenAI

            client = AsyncOpenAI(api_key=api_key, timeout=30, max_retries=2)
        self.client, self.model, self.dim = client, model, dim
        self.name = f"openai:{model}"
        self.tokens = 0

    async def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs: list[list[float]] = []
        for i in range(0, len(texts), 256):
            resp = await self.client.embeddings.create(model=self.model, input=texts[i : i + 256])
            self.tokens += getattr(resp.usage, "total_tokens", 0) or 0
            vecs.extend(d.embedding for d in resp.data)
        arr = np.array(vecs, dtype=np.float32)
        return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-9)


@dataclass
class Region:
    text: str
    box: Box


def page_regions(page: OcrPage, texts: list[str] | None = None, max_words: int = 6) -> list[Region]:
    """Retrieval 'patches': one per OCR line, long lines cut into word chunks with proportional boxes."""
    regions: list[Region] = []
    for i, line in enumerate(page.lines):
        text = (texts[i] if texts is not None else line.text).strip()
        if not text:
            continue
        words = text.split()
        if len(words) <= max_words:
            regions.append(Region(text, line.box))
            continue
        x0, y0, x1, y1 = line.box
        total = max(1, len(text))
        pos = 0
        for j in range(0, len(words), max_words):
            chunk = " ".join(words[j : j + max_words])
            start = text.find(chunk, pos)
            start = pos if start < 0 else start
            pos = start + len(chunk)
            bx0 = x0 + round((x1 - x0) * start / total)
            bx1 = x0 + round((x1 - x0) * pos / total)
            regions.append(Region(chunk, (bx0, y0, bx1, y1)))
    return regions


def query_tokens(query: str, limit: int = 12) -> list[str]:
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9.\-]*", query)
    toks = [w for w in words if w.lower() not in STOP]
    return toks[:limit] or words[:limit]


@dataclass
class PageHit:
    score: float
    matches: list[tuple[str, int, float]]  # (query token, region index, similarity)


def maxsim(query_vecs: np.ndarray, page_vecs: np.ndarray, tokens: list[str]) -> PageHit:
    """Late-interaction score of one page. Vectors must be L2-normalised."""
    if len(page_vecs) == 0 or len(query_vecs) == 0:
        return PageHit(0.0, [])
    sims = query_vecs @ page_vecs.T  # [q, regions]
    best_idx = sims.argmax(axis=1)
    best = sims.max(axis=1)
    return PageHit(
        float(best.mean()),
        [(tokens[i], int(best_idx[i]), float(best[i])) for i in range(len(tokens))],
    )
