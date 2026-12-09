import json
from types import SimpleNamespace
from typing import Sequence

import pytest

import wikibot.store as store_module
from wikibot.store import EmbeddingStore, chunk_text, normalize_vector


class FakeProvider:
    def __init__(self, vectors: dict[str, Sequence[float]] | None = None, model: str = "model-a") -> None:
        self.settings = SimpleNamespace(embedding_model=model)
        self.vectors = vectors or {}
        self.calls: list[list[str]] = []

    async def embed(self, inputs: str | Sequence[str]) -> list[list[float]]:
        texts = [inputs] if isinstance(inputs, str) else list(inputs)
        self.calls.append(texts)
        return [list(self.vectors.get(text, (1.0, 0.0))) for text in texts]


def test_chunk_text_uses_bounded_overlapping_character_windows() -> None:
    assert chunk_text("abcdefghij", chunk_size=4, chunk_overlap=1) == ["abcd", "defg", "ghij"]
    assert chunk_text("  first\nsecond  ", chunk_size=8, chunk_overlap=0) == ["first", "second"]
    assert chunk_text("   ", chunk_size=4, chunk_overlap=1) == []


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [(0, 0), (4, -1), (4, 4), (4, 5)],
)
def test_chunk_text_rejects_invalid_size_or_overlap(chunk_size: int, chunk_overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_text("some content", chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def test_normalize_vector_validates_and_normalizes_values() -> None:
    assert normalize_vector([3, 4]) == pytest.approx([0.6, 0.8])
    for vector in ([], [0, 0], [1, float("nan")], [1, float("inf")], [True, 1]):
        with pytest.raises(ValueError):
            normalize_vector(vector)


@pytest.mark.asyncio
async def test_upsert_reload_and_search_rank_results(tmp_path) -> None:
    path = tmp_path / "nested" / "embeddings.json"
    provider = FakeProvider({"alpha": [2, 0], "beta": [0, 4], "question": [1, 0]})
    store = EmbeddingStore(path, provider, chunk_size=100, chunk_overlap=10)

    first = await store.upsert(title="Alpha", url="https://example.test/a", content="alpha")
    second = await store.upsert(title="Beta", url="https://example.test/b", content="beta")
    assert first.chunks_added == 1
    assert second.total_chunks == 2
    assert json.loads(path.read_text(encoding="utf-8"))["embedding_model"] == "model-a"

    reloaded = EmbeddingStore(path, provider, chunk_size=100, chunk_overlap=10)
    results = await reloaded.search("question", top_k=2, min_score=0.1)
    assert [result.title for result in results] == ["Alpha"]
    assert results[0].url == "https://example.test/a"
    assert results[0].text == "alpha"
    assert results[0].score == pytest.approx(1.0)
    assert provider.calls[-1] == ["question"]


@pytest.mark.asyncio
async def test_upsert_is_idempotent_and_reuses_unchanged_chunk_vectors(tmp_path) -> None:
    provider = FakeProvider({"aaaa": [1, 0], "bbbb": [0, 1], "cccc": [1, 1]})
    store = EmbeddingStore(tmp_path / "store.json", provider, chunk_size=4, chunk_overlap=0)

    await store.upsert(title="Doc", url="https://example.test/doc", content="aaaabbbb")
    assert provider.calls == [["aaaa", "bbbb"]]
    unchanged = await store.upsert(title="Doc", url="https://example.test/doc", content="aaaabbbb")
    assert unchanged.chunks_added == 0
    assert provider.calls == [["aaaa", "bbbb"]]

    updated = await store.upsert(title="Doc", url="https://example.test/doc", content="aaaacccc")
    assert updated.chunks_added == 1
    assert updated.total_chunks == 2
    assert provider.calls[-1] == ["cccc"]
    results = await store.search("aaaa", min_score=0)
    assert {result.text for result in results} == {"aaaa", "cccc"}


@pytest.mark.asyncio
async def test_search_threshold_and_empty_store_do_not_embed(tmp_path) -> None:
    provider = FakeProvider({"query": [1, 0], "orthogonal": [0, 1]})
    store = EmbeddingStore(tmp_path / "store.json", provider)
    assert await store.search("query") == []
    assert provider.calls == []

    await store.upsert(title="Doc", url="https://example.test/doc", content="orthogonal")
    assert await store.search("query", min_score=0.1) == []
    assert provider.calls[-1] == ["query"]


def test_model_mismatch_is_rejected_when_loading(tmp_path) -> None:
    path = tmp_path / "store.json"
    path.write_text(
        json.dumps({"version": 1, "embedding_model": "model-a", "dimension": None, "chunks": []}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="model"):
        EmbeddingStore(path, FakeProvider(model="model-b"))


@pytest.mark.asyncio
async def test_bad_provider_vectors_fail_without_persisting(tmp_path) -> None:
    path = tmp_path / "store.json"
    for vector in ([0, 0], [1, float("nan")]):
        provider = FakeProvider({"content": vector})
        store = EmbeddingStore(path, provider)
        with pytest.raises(ValueError):
            await store.upsert(title="Doc", url="https://example.test/doc", content="content")
        assert not path.exists()


@pytest.mark.asyncio
async def test_dimension_mismatch_does_not_replace_existing_source(tmp_path) -> None:
    path = tmp_path / "store.json"
    provider = FakeProvider({"original": [1, 0], "replacement": [1, 2, 3], "query": [1, 0]})
    store = EmbeddingStore(path, provider)
    await store.upsert(title="Original", url="https://example.test/doc", content="original")
    original_bytes = path.read_bytes()

    with pytest.raises(ValueError, match="dimension"):
        await store.upsert(title="Replacement", url="https://example.test/doc", content="replacement")

    assert path.read_bytes() == original_bytes
    results = await store.search("query", min_score=0)
    assert [result.title for result in results] == ["Original"]


@pytest.mark.asyncio
async def test_write_failure_preserves_previous_file_and_in_memory_data(tmp_path, monkeypatch) -> None:
    path = tmp_path / "store.json"
    provider = FakeProvider({"original": [1, 0], "replacement": [0, 1], "query": [1, 0]})
    store = EmbeddingStore(path, provider)
    await store.upsert(title="Original", url="https://example.test/doc", content="original")
    original_bytes = path.read_bytes()

    def fail_replace(source, destination) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(store_module.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated"):
        await store.upsert(title="Replacement", url="https://example.test/doc", content="replacement")

    assert path.read_bytes() == original_bytes
    monkeypatch.undo()
    results = await store.search("query", min_score=0)
    assert [result.title for result in results] == ["Original"]


def test_corrupt_store_data_is_rejected(tmp_path) -> None:
    path = tmp_path / "store.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="store"):
        EmbeddingStore(path, FakeProvider())