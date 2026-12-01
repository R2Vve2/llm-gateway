"""Exact and semantic response caches, plus PII redaction.

Exact cache: key = hash of (model alias, full message list, max_tokens).
Semantic cache: embeds the last user message; a new request whose embedding has cosine
similarity >= threshold with a cached one (same alias, same system prompt and same earlier
turns) reuses the answer. "What's your refund policy?" and "what is the refund policy" hit
the same entry. The threshold trades hit rate against the risk of a wrong cached answer.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import OrderedDict

import numpy as np


class HashingEmbedder:
    """Dependency-free lexical embedder (word + char-trigram hashing). Swap in a real
    sentence-embedding model for paraphrase-level matching."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def embed(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        words = re.findall(r"\w+", text.lower())
        for f in words + [f"#{w[i:i + 3]}" for w in words for i in range(max(1, len(w) - 2))]:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v


def _key(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class ExactCache:
    def __init__(self, max_entries: int = 10_000, ttl_s: float = 3600):
        self.data: OrderedDict[str, tuple[float, dict]] = OrderedDict()
        self.max_entries, self.ttl_s = max_entries, ttl_s
        self.lock = threading.Lock()

    def get(self, alias: str, messages: list[dict], max_tokens) -> dict | None:
        k = _key([alias, messages, max_tokens])
        with self.lock:
            hit = self.data.get(k)
            if hit and time.time() - hit[0] < self.ttl_s:
                self.data.move_to_end(k)  # LRU
                return hit[1]
            self.data.pop(k, None)
        return None

    def put(self, alias: str, messages: list[dict], max_tokens, response: dict) -> None:
        with self.lock:
            self.data[_key([alias, messages, max_tokens])] = (time.time(), response)
            while len(self.data) > self.max_entries:
                self.data.popitem(last=False)


class SemanticCache:
    def __init__(self, threshold: float = 0.9, max_entries: int = 5_000, ttl_s: float = 3600, embedder=None):
        self.threshold, self.max_entries, self.ttl_s = threshold, max_entries, ttl_s
        self.embedder = embedder or HashingEmbedder()
        self.keys: list[str] = []
        self.vecs: list[np.ndarray] = []
        self.entries: list[tuple[float, dict]] = []
        self.lock = threading.Lock()

    @staticmethod
    def _split(messages: list[dict]) -> tuple[str, str] | None:
        if not messages or messages[-1]["role"] != "user" or not isinstance(messages[-1]["content"], str):
            return None
        return _key(messages[:-1]), messages[-1]["content"]

    def get(self, alias: str, messages: list[dict]) -> tuple[dict, float] | None:
        split = self._split(messages)
        if split is None:
            return None
        context, query = split
        ctx_key = _key([alias, context])
        q = self.embedder.embed(query)
        with self.lock:
            best, best_sim = None, -1.0
            now = time.time()
            for i, (k, v) in enumerate(zip(self.keys, self.vecs, strict=True)):
                if k != ctx_key or now - self.entries[i][0] > self.ttl_s:
                    continue
                sim = float(v @ q)
                if sim > best_sim:
                    best, best_sim = i, sim
            if best is not None and best_sim >= self.threshold:
                return self.entries[best][1], best_sim
        return None

    def put(self, alias: str, messages: list[dict], response: dict) -> None:
        split = self._split(messages)
        if split is None:
            return
        context, query = split
        with self.lock:
            self.keys.append(_key([alias, context]))
            self.vecs.append(self.embedder.embed(query))
            self.entries.append((time.time(), response))
            if len(self.keys) > self.max_entries:
                self.keys.pop(0)
                self.vecs.pop(0)
                self.entries.pop(0)


PII_PATTERNS = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("PHONE", re.compile(r"(?<!\w)\+?\d[\d ()-]{7,}\d(?!\w)")),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")),
]


def redact(text: str) -> tuple[str, dict[str, int]]:
    counts: dict[str, int] = {}
    for label, pat in PII_PATTERNS:
        text, n = pat.subn(f"[{label}]", text)
        if n:
            counts[label] = n
    return text, counts
