"""Pluggable local embedding backends with an honest fallback.

Resolution order for ``auto``:

1. ``sentence-transformers`` (semantic, 384-d MiniLM by default);
2. ``fastembed`` (semantic, ONNX, no torch);
3. a deterministic hashing embedder (lexical).

The fallback is *not* semantic and the API says so explicitly: ``kind`` is
``lexical`` and ``fallback_reason`` names what is missing.  Base installs
stay light; ``pip install -e .[knowledge]`` enables the preferred backend.
"""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from typing import List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "Embedder",
    "EmbeddingBackendError",
    "FastEmbedEmbedder",
    "HashingEmbedder",
    "SentenceTransformerEmbedder",
    "cosine_top_k",
    "decode_vector",
    "describe_embedder",
    "encode_vector",
    "get_embedder",
]

_WORD = re.compile(r"[a-z0-9']+")


class EmbeddingBackendError(RuntimeError):
    """The requested backend is present but could not be initialized."""


class Embedder:
    """Minimal backend contract used by the knowledge service."""

    name: str = "base"
    kind: str = "unknown"
    dim: int = 0
    requested: str = "auto"
    fallback_reason: Optional[str] = None

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]

    def describe(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "dim": int(self.dim),
            "requested": self.requested,
            "semantic": self.kind == "semantic",
            "fallback_reason": self.fallback_reason,
        }


class HashingEmbedder(Embedder):
    """Deterministic feature hashing fallback (lexical, not semantic).

    Uses BLAKE2b so the vector is stable across processes and machines —
    Python's built-in ``hash`` is salted and would break persistence.
    """

    name = "hashing-v1"
    kind = "lexical"

    def __init__(self, dim: int = 384, *, requested: str = "hashing",
                 fallback_reason: Optional[str] = None) -> None:
        self.dim = int(dim)
        self.requested = requested
        self.fallback_reason = fallback_reason

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        tokens = _WORD.findall((text or "").lower())
        for index, token in enumerate(tokens):
            features: List[Tuple[str, float]] = [(token, 1.0)]
            if index > 0:
                features.append((f"{tokens[index - 1]} {token}", 0.5))
            for feature, weight in features:
                digest = hashlib.blake2b(
                    feature.encode("utf-8"), digest_size=8
                ).digest()
                slot = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] & 1 else -1.0
                vector[slot] += sign * weight
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector /= norm
        return vector

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._vector(text) for text in texts]).astype(
            np.float32, copy=False
        )


class SentenceTransformerEmbedder(Embedder):
    """Preferred semantic backend; imports torch lazily."""

    kind = "semantic"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise EmbeddingBackendError(
                "sentence-transformers is not installed"
            ) from exc
        try:
            self._model = SentenceTransformer(model_name)
        except Exception as exc:  # pragma: no cover - model download/load
            raise EmbeddingBackendError(
                f"could not load sentence-transformers model {model_name!r}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        self.name = f"sentence-transformers:{model_name}"
        self.dim = int(self._model.get_sentence_embedding_dimension() or 384)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        matrix = self._model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(matrix, dtype=np.float32)


class FastEmbedEmbedder(Embedder):
    """ONNX semantic backend without the torch dependency."""

    kind = "semantic"

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise EmbeddingBackendError("fastembed is not installed") from exc
        try:
            self._model = TextEmbedding(model_name=model_name)
            probe = next(iter(self._model.embed(["dimension probe"])))
        except Exception as exc:  # pragma: no cover - model download/load
            raise EmbeddingBackendError(
                f"could not load fastembed model {model_name!r}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        self.name = f"fastembed:{model_name}"
        self.dim = int(len(probe))

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        matrix = np.vstack(
            [np.asarray(vector, dtype=np.float32) for vector in self._model.embed(list(texts))]
        )
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (matrix / norms).astype(np.float32, copy=False)


def _fastembed_model_name(model_name: str) -> str:
    if "/" in model_name:
        return model_name
    return f"sentence-transformers/{model_name}"


@lru_cache(maxsize=8)
def _build_embedder(backend: str, model_name: str) -> Embedder:
    requested = backend
    if backend in {"sentence-transformers", "sentence_transformers", "st"}:
        try:
            embedder = SentenceTransformerEmbedder(model_name)
        except EmbeddingBackendError as exc:
            return HashingEmbedder(requested=requested, fallback_reason=str(exc))
        embedder.requested = requested
        return embedder
    if backend == "fastembed":
        try:
            embedder = FastEmbedEmbedder(_fastembed_model_name(model_name))
        except EmbeddingBackendError as exc:
            return HashingEmbedder(requested=requested, fallback_reason=str(exc))
        embedder.requested = requested
        return embedder
    if backend == "hashing":
        return HashingEmbedder(requested=requested)
    # auto: semantic if available, otherwise lexical + an explicit reason.
    try:
        embedder = SentenceTransformerEmbedder(model_name)
        embedder.requested = requested
        return embedder
    except EmbeddingBackendError as st_exc:
        st_reason = str(st_exc)
    try:
        embedder = FastEmbedEmbedder(_fastembed_model_name(model_name))
        embedder.requested = requested
        return embedder
    except EmbeddingBackendError as fe_exc:
        return HashingEmbedder(
            requested=requested,
            fallback_reason=(
                f"{st_reason}; {fe_exc}. Retrieval uses deterministic lexical "
                "hashing until a semantic backend is installed."
            ),
        )


def get_embedder(
    backend: Optional[str] = None,
    model_name: Optional[str] = None,
    *,
    settings: Optional[object] = None,
) -> Embedder:
    """Resolve (and cache) the configured embedding backend."""
    if settings is None and backend is None:
        from ..config import get_settings

        settings = get_settings()
    if settings is not None:
        backend = backend or str(
            getattr(settings, "knowledge_embedding_backend", "auto")
        )
        model_name = model_name or str(
            getattr(settings, "knowledge_embedding_model", "all-MiniLM-L6-v2")
        )
    backend = (backend or "auto").strip().lower()
    model_name = (model_name or "all-MiniLM-L6-v2").strip()
    if backend not in {"auto", "hashing", "fastembed", "sentence-transformers",
                       "sentence_transformers", "st"}:
        backend = "auto"
    return _build_embedder(backend, model_name)


def describe_embedder(embedder: Optional[Embedder] = None) -> dict:
    return (embedder or get_embedder()).describe()


def encode_vector(vector: np.ndarray) -> bytes:
    """Serialize a float32 vector little-endian (portable across platforms)."""
    return np.asarray(vector, dtype="<f4").tobytes()


def decode_vector(blob: bytes, dim: Optional[int] = None) -> np.ndarray:
    vector = np.frombuffer(blob, dtype="<f4").astype(np.float32, copy=True)
    if dim is not None and vector.size != int(dim):
        raise ValueError(
            f"embedding dimension mismatch: stored {vector.size}, expected {dim}"
        )
    return vector


def cosine_top_k(
    query: np.ndarray, matrix: np.ndarray, k: int
) -> List[Tuple[int, float]]:
    """Cosine top-k over an L2-normalized matrix (dot product)."""
    if matrix.size == 0 or k <= 0:
        return []
    query = np.asarray(query, dtype=np.float32)
    norm = float(np.linalg.norm(query))
    if norm == 0:
        return []
    scores = matrix @ (query / norm)
    order = np.argsort(-scores, kind="stable")[: int(k)]
    return [(int(index), float(scores[index])) for index in order]
