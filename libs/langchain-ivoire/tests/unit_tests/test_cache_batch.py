"""Batched translation, the caching backend and the offline embeddings of the fake backend."""

from __future__ import annotations

import json
import math
from typing import Any

import httpx
import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_tests.integration_tests import EmbeddingsIntegrationTests
from langchain_tests.unit_tests import EmbeddingsUnitTests

from langchain_ivoire import (
    CachedBackend,
    FakeBackend,
    IvoireBackend,
    IvoireEmbeddings,
    IvoireRateLimitError,
    IvoireSpeaker,
    IvoireTranslator,
    RemoteBackend,
    with_language,
)
from tests.unit_tests._api_fixtures import translate_body

OFFLINE = FakeBackend()


class TestEmbeddingsStandardUnit(EmbeddingsUnitTests):
    @property
    def embeddings_class(self) -> type[Embeddings]:
        return IvoireEmbeddings

    @property
    def embedding_model_params(self) -> dict[str, Any]:
        return {"backend": OFFLINE}


class TestEmbeddingsStandardOffline(EmbeddingsIntegrationTests):
    """The standard embeddings suite, run on the fake backend (no network)."""

    @property
    def embeddings_class(self) -> type[Embeddings]:
        return IvoireEmbeddings

    @property
    def embedding_model_params(self) -> dict[str, Any]:
        return {"backend": OFFLINE}


# ---- offline embeddings -------------------------------------------------------------------------
def test_fake_embeddings_are_deterministic_normalised_and_meaningful() -> None:
    emb = IvoireEmbeddings(backend=FakeBackend())
    a, b, c = emb.embed_documents(["Bla di like.", "bla di like", "Nnɔsua kpalɛ."])
    assert len(a) == 64 and math.isclose(sum(x * x for x in a), 1.0, rel_tol=1e-4)
    assert a == IvoireEmbeddings(backend=FakeBackend()).embed_documents(["Bla di like."])[0]

    def cos(u: list[float], v: list[float]) -> float:
        return sum(x * y for x, y in zip(u, v, strict=True))

    assert cos(a, b) > 0.8 > cos(a, c)
    assert len(FakeBackend(embedding_size=16).embed(["a"])[0]) == 16
    with pytest.raises(ValueError, match="embedding_size"):
        FakeBackend(embedding_size=0)


def test_a_vector_store_works_offline() -> None:
    store = InMemoryVectorStore(IvoireEmbeddings(backend=FakeBackend()))
    store.add_texts(["Bla di like.", "Nnɔsua kpalɛ.", "M ma yo amun like."])
    assert store.similarity_search("bla di like", k=1)[0].page_content == "Bla di like."


def test_a_backend_without_embeddings_says_so() -> None:
    with pytest.raises(NotImplementedError):
        IvoireBackend().embed(["a"])


# ---- batch: one request per direction -----------------------------------------------------------
def _remote() -> tuple[RemoteBackend, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        body = json.loads(req.content)
        if "boom" in body["texts"]:
            return httpx.Response(
                429,
                headers={"content-type": "application/problem+json"},
                json={"type": "about:blank", "title": "x", "status": 429, "code": "rate_limited"},
            )
        return httpx.Response(
            200,
            json=translate_body(
                [t.upper() for t in body["texts"]], source=body["source"], target=body["target"]
            ),
        )

    t = httpx.MockTransport(handler)
    be = RemoteBackend(
        base_url="https://api.example.test",
        client=httpx.Client(transport=t),
        async_client=httpx.AsyncClient(transport=t),
        max_retries=0,
    )
    return be, seen


async def test_batch_of_a_hundred_texts_is_four_requests() -> None:
    be, seen = _remote()
    tr = IvoireTranslator(source="fra", target="bci", backend=be)
    texts = [f"phrase {i}" for i in range(100)]
    out = tr.batch(texts)
    assert [o.text for o in out] == [t.upper() for t in texts] and len(seen) == 4
    assert out[7].source_text == "phrase 7" and (out[7].source, out[7].target) == ("fra", "bci")
    again = await tr.abatch(texts[:40])
    assert [o.text for o in again] == [t.upper() for t in texts[:40]] and len(seen) == 6
    assert tr.batch([]) == []


def test_batch_groups_mixed_directions_and_keeps_the_order() -> None:
    be, seen = _remote()
    tr = IvoireTranslator(source="fra", target="bci", backend=be)
    inputs: list[Any] = [
        "un",
        {"text": "deux", "source": "bci", "target": "fra"},
        "trois",
        {"text": "quatre", "style": "formal"},
    ]
    out = tr.batch(inputs)
    assert [o.text for o in out] == ["UN", "DEUX", "TROIS", "QUATRE"]
    assert [(o.source, o.target, o.style) for o in out] == [
        ("fra", "bci", "everyday"),
        ("bci", "fra", "everyday"),
        ("fra", "bci", "everyday"),
        ("fra", "bci", "formal"),
    ]
    sent = [json.loads(r.content) for r in seen]
    assert sorted(len(b["texts"]) for b in sent) == [1, 1, 2]


def test_batch_return_exceptions_marks_only_the_failed_group() -> None:
    be, _ = _remote()
    tr = IvoireTranslator(source="fra", target="bci", backend=be)
    out: list[Any] = tr.batch(
        ["un", {"text": "boom", "source": "bci", "target": "fra"}], return_exceptions=True
    )
    assert out[0].text == "UN" and isinstance(out[1], IvoireRateLimitError)
    with pytest.raises(IvoireRateLimitError):
        tr.batch(["boom"])


def test_batch_matches_invoke(fake: FakeBackend) -> None:
    tr = IvoireTranslator(source="bci", target="eng", backend=fake)
    one = tr.invoke("Bla di like.")
    (many,) = tr.batch(["Bla di like."])
    assert (many.text, many.via) == (one.text, one.via)


# ---- the caching backend ------------------------------------------------------------------------
async def test_repeated_translations_are_served_from_memory(fake: FakeBackend) -> None:
    cached = CachedBackend(fake)
    tr = IvoireTranslator(source="fra", target="bci", backend=cached)
    first = tr.invoke("Venez manger.")
    assert tr.invoke("Venez manger.") == first
    assert (await tr.ainvoke("Venez manger.")) == first
    assert len([c for c in fake.calls if c[0] == "translate"]) == 1
    assert cached.stats == {"hits": 2, "misses": 1, "entries": 1}
    assert cached.name == "fake" and "entries=1" in repr(cached)


def test_a_batch_only_sends_what_is_missing(fake: FakeBackend) -> None:
    cached = CachedBackend(fake)
    cached.translate(["a", "b"], source="fra", target="bci")
    out = cached.translate(["b", "c", "c", "a"], source="fra", target="bci")
    assert fake.calls[-1][1]["texts"] == ["c"]
    assert [t.source_text for t in out] == ["b", "c", "c", "a"]
    # another direction, register or translator is another entry
    cached.translate(["a"], source="fra", target="bci", style="formal")
    assert fake.calls[-1][1]["style"] == "formal"


def test_entries_expire_and_the_oldest_are_dropped(
    fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [100.0]
    monkeypatch.setattr("langchain_ivoire.backends.cache.time.monotonic", lambda: now[0])
    cached = CachedBackend(fake, ttl=10, max_entries=2)
    cached.translate(["a"], source="fra", target="bci")
    now[0] += 11
    cached.translate(["a"], source="fra", target="bci")
    assert cached.stats["misses"] == 2
    cached.translate(["b", "c"], source="fra", target="bci")
    assert cached.stats["entries"] == 2
    cached.clear()
    assert cached.stats == {"hits": 0, "misses": 0, "entries": 0}


async def test_embeddings_and_optional_speech_are_cached(fake: FakeBackend, wav: bytes) -> None:
    cached = CachedBackend(fake, cache_speech=True)
    emb = IvoireEmbeddings(backend=cached)
    v = emb.embed_query("bla di like")
    v.append(1.0)  # the caller's list is its own
    assert len(emb.embed_query("bla di like")) == 64
    assert await emb.aembed_query("bla di like") == emb.embed_query("bla di like")
    assert len([c for c in fake.calls if c[0] == "embed"]) == 1

    say = IvoireSpeaker(backend=cached, voice="konan")
    assert say.invoke("Bla di like.") == say.invoke("Bla di like.")
    assert len([c for c in fake.calls if c[0] == "synthesize"]) == 1
    IvoireSpeaker(backend=cached).invoke("Bla di like.")  # another voice: another clip
    assert len([c for c in fake.calls if c[0] == "synthesize"]) == 2

    plain = CachedBackend(fake)
    plain.synthesize("a", lang="bci")
    plain.synthesize("a", lang="bci")
    plain.transcribe(wav, lang="bci")
    plain.transcribe(wav, lang="bci")
    assert plain.stats["entries"] == 0
    assert list(plain.synthesize_stream("a", lang="bci"))


def test_everything_else_passes_through(fake: FakeBackend) -> None:
    be, _ = _remote()
    cached = CachedBackend(be)
    cached.translate(["a"], source="fra", target="bci")
    assert cached.usage["requests"] == 1 and cached.base_url == "https://api.example.test"
    llm = FakeListChatModel(responses=["Je vais bien, merci."])
    chat = with_language(llm, backend=CachedBackend(fake))
    assert chat.invoke("N tɛ, an ti sɛn?").content == "N liɛ yo'a kpa, n yo."
    with pytest.raises(TypeError):
        CachedBackend("fake")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_entries"):
        CachedBackend(fake, max_entries=0)
    with pytest.raises(AttributeError):
        _ = cached.no_such_thing
