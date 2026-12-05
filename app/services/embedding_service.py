"""
CPU-fast local embedding service backed by bge-small-en-v1.5 (Q8_0 GGUF) via llama-cpp-python.

Shared across Schema-RAG (retrieving relevant DDL/view cards) and Hybrid Semantic
Item Search (matching synonyms like 'fasteners' -> 'Stainless Steel Hex Bolt M8 Pack').
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np
from llama_cpp import Llama

from app.schemas import SemanticItemMatch
from app.services import item_service

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_EMBEDDING_MODEL_PATH = PROJECT_ROOT / "models" / "bge-small-en-v1.5-q8_0.gguf"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def resolve_embedding_model_path() -> Path:
    env_path = os.getenv("INVENTORY_EMBED_MODEL_PATH")
    return Path(env_path) if env_path else DEFAULT_EMBEDDING_MODEL_PATH


class LocalEmbedder:
    """Thread-safe local CPU embedder (~12 ms/embed on i5-10310U)."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        path = Path(model_path) if model_path is not None else resolve_embedding_model_path()
        self.model_path = path
        self._lock = threading.Lock()
        self._doc_cache: dict[str, np.ndarray] = {}
        self._llm = Llama(
            model_path=str(path),
            embedding=True,
            n_ctx=512,
            n_threads=4,
            n_threads_batch=4,
            flash_attn=False,
            use_mmap=True,
            verbose=False,
        )

    @staticmethod
    def _normalize(vec: list[float]) -> np.ndarray:
        arr = np.asarray(vec, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 0.0 else arr

    def embed_document(self, text: str) -> np.ndarray:
        cached = self._doc_cache.get(text)
        if cached is not None:
            return cached
        with self._lock:
            cached = self._doc_cache.get(text)
            if cached is not None:
                return cached
            vec = self._normalize(self._llm.embed(text))
            self._doc_cache[text] = vec
            return vec

    def embed_query(self, query: str) -> np.ndarray:
        prefixed = f"{BGE_QUERY_PREFIX}{query.strip()}"
        with self._lock:
            return self._normalize(self._llm.embed(prefixed))


_embedder_instance: LocalEmbedder | None = None
_embedder_init_lock = threading.Lock()


def get_embedder() -> LocalEmbedder:
    global _embedder_instance
    if _embedder_instance is None:
        with _embedder_init_lock:
            if _embedder_instance is None:
                _embedder_instance = LocalEmbedder()
    return _embedder_instance


def semantic_search_items(
    query: str,
    station_code: str | None = None,
    min_qty: int | None = None,
    min_qty_exclusive: bool = False,
    max_qty: int | None = None,
    max_qty_exclusive: bool = False,
    top_k: int = 5,
    min_score: float = 0.50,
    db_path: str | Path | None = None,
) -> list[SemanticItemMatch]:
    """
    Hybrid search: applies exact SQL filters via `item_service.list_items`,
    then ranks matching rows semantically by `ItemDesc` cosine similarity.
    """
    candidates = item_service.list_items(
        station_code=station_code,
        min_qty=min_qty,
        min_qty_exclusive=min_qty_exclusive,
        max_qty=max_qty,
        max_qty_exclusive=max_qty_exclusive,
        db_path=db_path,
    )
    if not candidates:
        return []

    embedder = get_embedder()
    q_vec = embedder.embed_query(query)
    scored: list[SemanticItemMatch] = []
    for item in candidates:
        d_vec = embedder.embed_document(item.ItemDesc)
        score = float(np.dot(q_vec, d_vec))
        if score >= min_score:
            scored.append(SemanticItemMatch(item=item, score=round(score, 4)))

    scored.sort(key=lambda m: (-m.score, m.item.ItemCode))
    return scored[:top_k]
