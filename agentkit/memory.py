"""Long-term memory: a SQLite store with hybrid retrieval.

Each memory is a short text with tags and a timestamp. Retrieval combines three signals:

- BM25 over word tokens (exact terms, rare words weigh more),
- cosine similarity of hashed character-trigram vectors (catches spelling variants and
  word forms that BM25 misses: "deploy" vs "deployment"),
- recency, with an exponential half-life,

blended with weights that a test checks for sensible behaviour. Everything is stdlib:
no embedding model or vector database, so it runs anywhere and is reproducible.
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
import time
import zlib
from collections import Counter
from dataclasses import dataclass

_WORD = re.compile(r"[a-z0-9]+")
_STOP = set("a an and are as at be but by for from has have i in is it its of on or that the this to was were will with you your we our".split())
DIM = 2048


_SUFFIXES = ("ations", "ation", "ments", "ment", "ings", "ing", "ies", "ers", "er", "ed", "es", "ly", "s")


def stem(w: str) -> str:
    """A deliberately light suffix stripper: deployment, deploys, deployed -> deploy."""
    for suf in _SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def words(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOP]


def trigram_vector(text: str) -> dict[int, float]:
    """Feature-hashed character trigrams of each word, L2-normalised (a sparse vector)."""
    counts = Counter()
    for w in words(text):
        padded = f"#{w}#"
        for i in range(len(padded) - 2):
            counts[zlib.crc32(padded[i:i + 3].encode()) % DIM] += 1
    norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
    return {k: v / norm for k, v in counts.items()}


def cosine(a: dict, b: dict) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())


@dataclass
class Memory:
    id: int
    text: str
    tags: list
    created: float
    score: float = 0.0


class MemoryStore:
    def __init__(self, path=":memory:", half_life_days=30.0, weights=(0.55, 0.35, 0.10), now=time.time):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS memories (id INTEGER PRIMARY KEY, text TEXT NOT NULL, tags TEXT NOT NULL, created REAL NOT NULL)")
        self.db.commit()
        self.half_life = half_life_days * 86400
        self.w_bm25, self.w_vec, self.w_recent = weights
        self.now = now

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.db.close()
        except Exception:
            pass

    def add(self, text: str, tags=()) -> int:
        text = text.strip()
        if not text:
            raise ValueError("empty memory")
        cur = self.db.execute("INSERT INTO memories (text, tags, created) VALUES (?, ?, ?)", (text, json.dumps(sorted(set(tags))), self.now()))
        self.db.commit()
        return cur.lastrowid

    def forget(self, memory_id: int) -> bool:
        cur = self.db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        self.db.commit()
        return cur.rowcount > 0

    def all(self) -> list[Memory]:
        return [Memory(i, t, json.loads(g), c) for i, t, g, c in self.db.execute("SELECT id, text, tags, created FROM memories ORDER BY id")]

    def __len__(self):
        return self.db.execute("SELECT COUNT(*) FROM memories").fetchone()[0]

    def search(self, query: str, k=5, tag=None, k1=1.4, b=0.75) -> list[Memory]:
        docs = [m for m in self.all() if tag is None or tag in m.tags]
        if not docs:
            return []
        q_words, q_vec = [stem(w) for w in words(query)], trigram_vector(query)
        toks = [[stem(w) for w in words(m.text + " " + " ".join(m.tags))] for m in docs]
        n, avg = len(docs), (sum(map(len, toks)) / len(docs)) or 1.0
        df = Counter(w for t in toks for w in set(t))
        bm25 = []
        for t in toks:
            tf, s = Counter(t), 0.0
            for w in set(q_words):
                if w in tf:
                    idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                    s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(t) / avg))
            bm25.append(s)
        top = max(bm25) or 1.0
        now = self.now()
        for m, s in zip(docs, bm25):
            vec = cosine(q_vec, trigram_vector(m.text))
            recency = 0.5 ** ((now - m.created) / self.half_life)
            m.score = self.w_bm25 * s / top + self.w_vec * vec + self.w_recent * recency
        ranked = sorted(docs, key=lambda m: -m.score)
        if not ranked or ranked[0].score <= self.w_recent + 0.05:
            return []                                    # nothing beyond recency and noise
        cut = max(self.w_recent + 0.05, 0.5 * ranked[0].score)
        return [m for m in ranked[:k] if m.score >= cut]


def memory_tools(registry, store: MemoryStore):
    """Add remember / recall / forget tools backed by a MemoryStore."""

    @registry.register
    def remember(text: str, tags: list[str] = None) -> str:
        """Save a fact to long-term memory so it is available in later conversations.

        Args:
            text: One self-contained fact, e.g. "The staging server is staging.example.com".
            tags: Optional labels to group memories, e.g. ["project-x"].
        """
        return f"remembered as #{store.add(text, tags or [])}"

    @registry.register
    def recall(query: str, k: int = 5) -> str:
        """Search long-term memory. Returns the most relevant saved facts with their ids.

        Args:
            query: What you are trying to remember.
            k: How many memories to return at most.
        """
        hits = store.search(query, k=min(max(k, 1), 20))
        return "\n".join(f"#{m.id} ({m.score:.2f}) {m.text}" for m in hits) or "nothing relevant in memory"

    @registry.register(needs_approval=True)
    def forget(memory_id: int) -> str:
        """Delete one memory by id.

        Args:
            memory_id: The number shown by recall.
        """
        return "forgotten" if store.forget(memory_id) else f"no memory #{memory_id}"

    return registry
