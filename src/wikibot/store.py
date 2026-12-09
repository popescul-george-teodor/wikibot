"""Atomic JSON persistence and cosine search for Wikipedia text embeddings."""

import asyncio
import json
import math
import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any, Protocol


class EmbeddingProvider(Protocol):
    settings: Any

    async def embed(self, inputs: str | Sequence[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class _StoredChunk:
    title: str
    url: str
    text: str
    vector: list[float]


@dataclass(frozen=True)
class SearchResult:
    """A text passage ranked by cosine similarity to a search query."""

    title: str
    url: str
    text: str
    score: float


@dataclass(frozen=True)
class UpsertResult:
    """Summary of a completed source replacement."""

    chunks_added: int
    total_chunks: int


def chunk_text(content: str, *, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[str]:
    """Split text into bounded, overlapping character windows, trimming empty edges."""
    if not isinstance(content, str):
        raise TypeError("Content must be a string")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if isinstance(chunk_overlap, bool) or not isinstance(chunk_overlap, int):
        raise ValueError("chunk_overlap must be a non-negative integer")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size")

    chunks: list[str] = []
    start = 0
    while start < len(content):
        end = min(start + chunk_size, len(content))
        chunk = content[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(content):
            break
        start = end - chunk_overlap
    return chunks


def normalize_vector(vector: Sequence[Real], *, expected_dimension: int | None = None) -> list[float]:
    """Validate a finite, non-zero vector and return its unit-length form."""
    if isinstance(vector, (str, bytes)) or not isinstance(vector, Sequence):
        raise ValueError("Embedding vector must be a numeric sequence")
    if not vector:
        raise ValueError("Embedding vector must not be empty")

    values: list[float] = []
    for value in vector:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("Embedding vector values must be finite numbers")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("Embedding vector values must be finite numbers")
        values.append(number)

    if expected_dimension is not None and len(values) != expected_dimension:
        raise ValueError(
            f"Embedding dimension mismatch: expected {expected_dimension}, received {len(values)}"
        )
    magnitude = math.hypot(*values)
    if not math.isfinite(magnitude) or magnitude == 0:
        raise ValueError("Embedding vector must have a finite, non-zero magnitude")
    return [value / magnitude for value in values]


class EmbeddingStore:
    """Persist and search normalized text embeddings for one embedding model."""

    _FORMAT_VERSION = 1

    def __init__(
        self,
        path: str | Path,
        provider: EmbeddingProvider,
        *,
        embedding_model: str | None = None,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> None:
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        if isinstance(chunk_overlap, bool) or not isinstance(chunk_overlap, int):
            raise ValueError("chunk_overlap must be a non-negative integer")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size")

        provider_model = getattr(getattr(provider, "settings", None), "embedding_model", None)
        model = embedding_model or provider_model
        if not isinstance(model, str) or not model.strip():
            raise ValueError("An embedding model name is required")
        if provider_model is not None and model != provider_model:
            raise ValueError("embedding_model must match the provider's configured embedding model")

        self.path = Path(path)
        self.provider = provider
        self.embedding_model = model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._chunks, self._dimension = self._load()
        self._lock = asyncio.Lock()

    def _load(self) -> tuple[list[_StoredChunk], int | None]:
        if not self.path.exists():
            return [], None
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid embedding store at {self.path}") from exc

        if not isinstance(data, dict) or data.get("version") != self._FORMAT_VERSION:
            raise ValueError(f"Invalid embedding store format at {self.path}")
        stored_model = data.get("embedding_model")
        if not isinstance(stored_model, str) or not stored_model:
            raise ValueError(f"Invalid embedding model metadata in {self.path}")
        if stored_model != self.embedding_model:
            raise ValueError(
                f"Embedding model mismatch: store uses {stored_model!r}, provider uses {self.embedding_model!r}"
            )

        dimension = data.get("dimension")
        if dimension is not None and (
            isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0
        ):
            raise ValueError(f"Invalid embedding dimension metadata in {self.path}")
        records = data.get("chunks")
        if not isinstance(records, list):
            raise ValueError(f"Invalid chunks in embedding store at {self.path}")
        if records and dimension is None:
            raise ValueError(f"Embedding dimension is missing from {self.path}")
        if not records and dimension is not None:
            raise ValueError(f"Empty embedding store has an unexpected dimension in {self.path}")

        chunks: list[_StoredChunk] = []
        for record in records:
            if not isinstance(record, dict):
                raise ValueError(f"Invalid chunk record in embedding store at {self.path}")
            title, url, text = (record.get(field) for field in ("title", "url", "text"))
            if not all(isinstance(value, str) and value.strip() for value in (title, url, text)):
                raise ValueError(f"Invalid chunk text metadata in embedding store at {self.path}")
            try:
                vector = normalize_vector(record.get("vector"), expected_dimension=dimension)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid chunk vector in embedding store at {self.path}: {exc}") from exc
            chunks.append(_StoredChunk(title=title, url=url, text=text, vector=vector))
        return chunks, dimension

    async def upsert(self, *, title: str, url: str, content: str) -> UpsertResult:
        """Replace all chunks for a source, reusing vectors for unchanged text."""
        if not isinstance(title, str) or not title.strip():
            raise ValueError("title must be a non-empty string")
        if not isinstance(url, str) or not url.strip():
            raise ValueError("url must be a non-empty string")
        title = title.strip()
        url = url.strip()
        chunks = chunk_text(content, chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap)
        if not chunks:
            raise ValueError("content must contain non-whitespace text")

        async with self._lock:
            source_chunks = [chunk for chunk in self._chunks if chunk.url == url]
            vectors_by_text = {chunk.text: chunk.vector for chunk in source_chunks}
            reused = [vectors_by_text.get(text) for text in chunks]
            missing_indexes = [index for index, vector in enumerate(reused) if vector is None]
            dimension = self._dimension

            if missing_indexes:
                pending_texts = [chunks[index] for index in missing_indexes]
                raw_vectors = await self.provider.embed(pending_texts)
                if isinstance(raw_vectors, (str, bytes)) or not isinstance(raw_vectors, Sequence):
                    raise ValueError("Embedding provider returned an invalid vector collection")
                if len(raw_vectors) != len(pending_texts):
                    raise ValueError("Embedding provider returned an unexpected number of vectors")
                for index, raw_vector in zip(missing_indexes, raw_vectors, strict=True):
                    vector = normalize_vector(raw_vector, expected_dimension=dimension)
                    if dimension is None:
                        dimension = len(vector)
                    reused[index] = vector

            source_replacement = [
                _StoredChunk(title=title, url=url, text=text, vector=vector)
                for text, vector in zip(chunks, reused, strict=True)
                if vector is not None
            ]
            if len(source_replacement) != len(chunks):
                raise ValueError("Embedding provider did not return every required vector")

            other_sources = [chunk for chunk in self._chunks if chunk.url != url]
            candidate = other_sources + source_replacement
            if candidate != self._chunks or dimension != self._dimension:
                self._write(candidate, dimension)
                self._chunks = candidate
                self._dimension = dimension
            return UpsertResult(chunks_added=len(missing_indexes), total_chunks=len(candidate))

    async def search(
        self,
        query: str,
        *,
        top_k: int = 4,
        min_score: float = 0.2,
    ) -> list[SearchResult]:
        """Return the highest-scoring stored passages meeting the cosine threshold."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        if isinstance(min_score, bool) or not isinstance(min_score, Real) or not math.isfinite(min_score):
            raise ValueError("min_score must be a finite number")
        if min_score < -1 or min_score > 1:
            raise ValueError("min_score must be between -1 and 1")

        async with self._lock:
            if not self._chunks:
                return []
            raw_vectors = await self.provider.embed(query.strip())
            if isinstance(raw_vectors, (str, bytes)) or not isinstance(raw_vectors, Sequence) or len(raw_vectors) != 1:
                raise ValueError("Embedding provider returned an unexpected number of query vectors")
            query_vector = normalize_vector(raw_vectors[0], expected_dimension=self._dimension)

            scored = [
                (math.fsum(left * right for left, right in zip(query_vector, chunk.vector, strict=True)), index, chunk)
                for index, chunk in enumerate(self._chunks)
            ]
            ranked = sorted(scored, key=lambda item: (-item[0], item[1]))
            return [
                SearchResult(title=chunk.title, url=chunk.url, text=chunk.text, score=max(-1.0, min(1.0, score)))
                for score, _, chunk in ranked
                if score >= min_score
            ][:top_k]

    def _write(self, chunks: list[_StoredChunk], dimension: int | None) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self._FORMAT_VERSION,
            "embedding_model": self.embedding_model,
            "dimension": dimension,
            "chunks": [
                {"title": chunk.title, "url": chunk.url, "text": chunk.text, "vector": chunk.vector}
                for chunk in chunks
            ],
        }
        temporary_path: str | None = None
        try:
            file_descriptor, temporary_path = tempfile.mkstemp(
                prefix=f".{self.path.name}.", suffix=".tmp", dir=self.path.parent
            )
            with os.fdopen(file_descriptor, "w", encoding="utf-8") as temporary_file:
                json.dump(payload, temporary_file, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                temporary_file.write("\n")
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            os.replace(temporary_path, self.path)
        except Exception:
            if temporary_path is not None:
                try:
                    os.unlink(temporary_path)
                except FileNotFoundError:
                    pass
            raise