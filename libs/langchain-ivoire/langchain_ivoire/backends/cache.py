"""A backend that remembers answers: repeated texts cost one request, not one per turn."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Hashable, Iterator, Sequence
from typing import Any

from langchain_ivoire.backends.base import IvoireBackend, _speech_kw
from langchain_ivoire.types import Speech, SpeechChunk, Transcription, Translation

__all__ = ["CachedBackend"]


class CachedBackend(IvoireBackend):
    """Wrap any backend with an in-memory cache for translation, embeddings and (optionally) speech.

    Greetings, menu texts and fixed prompts come back on every turn of a conversation; the models
    behind the API give the same answer each time, so they can be served from memory. In a batch,
    only the texts that are not cached yet are sent.

    Example:
        .. code-block:: python

            from langchain_ivoire import CachedBackend, IvoireTranslator, RemoteBackend

            backend = CachedBackend(RemoteBackend(), ttl=3600)
            to_bci = IvoireTranslator(source="fra", target="bci", backend=backend)
            to_bci.invoke("Bonjour.")     # one request
            to_bci.invoke("Bonjour.")     # served from memory
            backend.stats                 # {'hits': 1, 'misses': 1, 'entries': 1}

    Args:
        backend: the backend that does the work.
        max_entries: entries kept; the least recently used are dropped first.
        ttl: seconds an entry stays valid (``None``: until it is dropped for space).
        cache_speech: also cache synthesised clips (off by default: clips are large).

    Speech recognition is never cached. Anything else the wrapped backend offers
    (``rate_limit``, ``usage``, ``last_request_id``, ...) is reachable through this object.
    """

    def __init__(
        self,
        backend: IvoireBackend,
        *,
        max_entries: int = 2048,
        ttl: float | None = None,
        cache_speech: bool = False,
    ) -> None:
        if not isinstance(backend, IvoireBackend):
            raise TypeError("CachedBackend wraps an IvoireBackend instance")
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        self.inner = backend
        self.name = backend.name
        self.max_entries = max_entries
        self.ttl = ttl
        self.cache_speech = cache_speech
        self.hits = 0
        self.misses = 0
        self._data: OrderedDict[Hashable, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def __repr__(self) -> str:
        return f"CachedBackend({self.inner!r}, entries={len(self._data)})"

    def __getattr__(self, item: str) -> Any:
        # only called for names this class does not define: pass them to the wrapped backend
        if item in ("inner", "_data", "_lock"):
            raise AttributeError(item)
        return getattr(self.inner, item)

    # ---- the cache ---------------------------------------------------------------------------
    @property
    def stats(self) -> dict[str, int]:
        """``{"hits", "misses", "entries"}`` since creation or the last :meth:`clear`."""
        return {"hits": self.hits, "misses": self.misses, "entries": len(self._data)}

    def clear(self) -> None:
        """Forget every entry and reset the counters."""
        with self._lock:
            self._data.clear()
            self.hits = self.misses = 0

    def _get(self, key: Hashable) -> Any:
        with self._lock:
            hit = self._data.get(key)
            if hit is not None and (self.ttl is None or time.monotonic() - hit[0] <= self.ttl):
                self._data.move_to_end(key)
                self.hits += 1
                return hit[1]
            if hit is not None:
                del self._data[key]
            self.misses += 1
            return None

    def _put(self, key: Hashable, value: Any) -> None:
        with self._lock:
            self._data[key] = (time.monotonic(), value)
            self._data.move_to_end(key)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)

    def _split(self, keys: list[Hashable]) -> tuple[list[Any], list[int]]:
        """Cached values (``None`` where missing) and the positions still to fetch, deduplicated."""
        found = [self._get(k) for k in keys]
        todo: list[int] = []
        seen: set[Hashable] = set()
        for i, (k, v) in enumerate(zip(keys, found, strict=True)):
            if v is None and k not in seen:
                seen.add(k)
                todo.append(i)
        return found, todo

    def _fill(
        self, keys: list[Hashable], found: list[Any], todo: list[int], new: list[Any]
    ) -> list[Any]:
        fresh = dict(zip((keys[i] for i in todo), new, strict=True))
        for k, v in fresh.items():
            self._put(k, v)
        return [v if v is not None else fresh[k] for k, v in zip(keys, found, strict=True)]

    # ---- translation -------------------------------------------------------------------------
    @staticmethod
    def _tkeys(
        texts: list[str], source: str, target: str, style: str, model: str | None
    ) -> list[Hashable]:
        return [("mt", source, target, style, model, t) for t in texts]

    def translate(
        self,
        texts: Sequence[str],
        *,
        source: str,
        target: str,
        style: str = "everyday",
        model: str | None = None,
    ) -> list[Translation]:
        texts = list(texts)
        kw = {"model": model} if model is not None else {}
        keys = self._tkeys(texts, source, target, style, model)
        found, todo = self._split(keys)
        new: list[Translation] = []
        if todo:
            new = self.inner.translate(
                [texts[i] for i in todo], source=source, target=target, style=style, **kw
            )
        elif not texts:  # still let the backend validate the direction
            self.inner.translate([], source=source, target=target, style=style, **kw)
        return self._fill(keys, found, todo, new)

    async def atranslate(
        self,
        texts: Sequence[str],
        *,
        source: str,
        target: str,
        style: str = "everyday",
        model: str | None = None,
    ) -> list[Translation]:
        texts = list(texts)
        kw = {"model": model} if model is not None else {}
        keys = self._tkeys(texts, source, target, style, model)
        found, todo = self._split(keys)
        new: list[Translation] = []
        if todo:
            new = await self.inner.atranslate(
                [texts[i] for i in todo], source=source, target=target, style=style, **kw
            )
        elif not texts:
            await self.inner.atranslate([], source=source, target=target, style=style, **kw)
        return self._fill(keys, found, todo, new)

    def translate_hop(
        self, texts: Sequence[str], *, source: str, target: str, style: str
    ) -> list[str]:
        return self.inner.translate_hop(texts, source=source, target=target, style=style)

    async def atranslate_hop(
        self, texts: Sequence[str], *, source: str, target: str, style: str
    ) -> list[str]:
        return await self.inner.atranslate_hop(texts, source=source, target=target, style=style)

    # ---- embeddings --------------------------------------------------------------------------
    def embed(self, texts: Sequence[str], *, kind: str = "document") -> list[list[float]]:
        texts = list(texts)
        keys: list[Hashable] = [("embed", kind, t) for t in texts]
        found, todo = self._split(keys)
        new = self.inner.embed([texts[i] for i in todo], kind=kind) if todo else []
        return [list(v) for v in self._fill(keys, found, todo, new)]

    async def aembed(self, texts: Sequence[str], *, kind: str = "document") -> list[list[float]]:
        texts = list(texts)
        keys: list[Hashable] = [("embed", kind, t) for t in texts]
        found, todo = self._split(keys)
        new = await self.inner.aembed([texts[i] for i in todo], kind=kind) if todo else []
        return [list(v) for v in self._fill(keys, found, todo, new)]

    # ---- speech ------------------------------------------------------------------------------
    def transcribe(self, audio: bytes, *, lang: str) -> Transcription:
        return self.inner.transcribe(audio, lang=lang)

    async def atranscribe(self, audio: bytes, *, lang: str) -> Transcription:
        return await self.inner.atranscribe(audio, lang=lang)

    def synthesize(
        self,
        text: str,
        *,
        lang: str,
        voice: str | None = None,
        response_format: str | None = None,
    ) -> Speech:
        kw = _speech_kw(voice, response_format)
        if not self.cache_speech:
            return self.inner.synthesize(text, lang=lang, **kw)
        key = ("tts", lang, voice, response_format, text)
        hit: Speech | None = self._get(key)
        if hit is None:
            hit = self.inner.synthesize(text, lang=lang, **kw)
            self._put(key, hit)
        return hit

    async def asynthesize(
        self,
        text: str,
        *,
        lang: str,
        voice: str | None = None,
        response_format: str | None = None,
    ) -> Speech:
        kw = _speech_kw(voice, response_format)
        if not self.cache_speech:
            return await self.inner.asynthesize(text, lang=lang, **kw)
        key = ("tts", lang, voice, response_format, text)
        hit: Speech | None = self._get(key)
        if hit is None:
            hit = await self.inner.asynthesize(text, lang=lang, **kw)
            self._put(key, hit)
        return hit

    def synthesize_stream(
        self, text: str, *, lang: str, voice: str | None = None, chunk_ms: int = 200
    ) -> Iterator[SpeechChunk]:
        return self.inner.synthesize_stream(text, lang=lang, voice=voice, chunk_ms=chunk_ms)

    def asynthesize_stream(
        self, text: str, *, lang: str, voice: str | None = None, chunk_ms: int = 200
    ) -> AsyncIterator[SpeechChunk]:
        return self.inner.asynthesize_stream(text, lang=lang, voice=voice, chunk_ms=chunk_ms)

    # ---- service info ------------------------------------------------------------------------
    def health(self) -> dict[str, Any]:
        return self.inner.health()

    async def ahealth(self) -> dict[str, Any]:
        return await self.inner.ahealth()

    def languages(self) -> list[dict[str, Any]]:
        return self.inner.languages()

    async def alanguages(self) -> list[dict[str, Any]]:
        return await self.inner.alanguages()

    def models(self) -> dict[str, Any]:
        return self.inner.models()

    async def amodels(self) -> dict[str, Any]:
        return await self.inner.amodels()

    def close(self) -> None:
        self.inner.close()

    async def aclose(self) -> None:
        await self.inner.aclose()
