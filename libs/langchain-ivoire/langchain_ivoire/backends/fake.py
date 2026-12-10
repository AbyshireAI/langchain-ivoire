"""Deterministic in-memory backend for tests, examples and offline development (no models, no network)."""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

from langchain_ivoire._audio import silent_wav, wav_info
from langchain_ivoire.backends.base import IvoireBackend
from langchain_ivoire.types import Speech, Transcription

__all__ = ["FakeBackend"]


class FakeBackend(IvoireBackend):
    """Scripted backend.

    Args:
        transcripts: what :meth:`transcribe` returns. A sequence is returned in order (cycling), a
            mapping is looked up by the audio bytes (or their sha256 hex digest).
        translations: ``{(source, target, text): translation}`` per hop. Unknown texts come back
            as ``"[source>target] text"`` so tests can see every hop.
        confidence: ASR confidence to report (a sequence is used in order, cycling).
        embedding_size: length of the vectors :meth:`embed` returns.

    :meth:`embed` returns deterministic vectors built from the words and letter groups of each
    text (accents ignored), so texts that share words are close and a small search index behaves
    sensibly offline. They carry no meaning across languages.

    Every call is recorded in :attr:`calls` as ``(method, args)``.
    """

    name = "fake"

    def __init__(
        self,
        transcripts: Sequence[str] | Mapping[Any, str] | None = None,
        translations: Mapping[tuple[str, str, str], str] | None = None,
        confidence: float | Sequence[float] = 0.95,
        sample_rate: int = 16000,
        embedding_size: int = 64,
    ) -> None:
        if embedding_size < 1:
            raise ValueError("embedding_size must be at least 1")
        self.embedding_size = embedding_size
        self.transcripts = transcripts if transcripts is not None else ["bla di like"]
        self.translations = dict(translations or {})
        self.confidence = confidence
        self.sample_rate = sample_rate
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._n_asr = 0

    def transcribe(self, audio: bytes, *, lang: str) -> Transcription:
        self.calls.append(("transcribe", {"bytes": len(audio), "lang": lang}))
        if isinstance(self.transcripts, Mapping):
            key = hashlib.sha256(audio).hexdigest()
            text = self.transcripts.get(audio, self.transcripts.get(key, ""))
        else:
            text = self.transcripts[self._n_asr % len(self.transcripts)] if self.transcripts else ""
        conf = self.confidence
        c = conf if isinstance(conf, (int, float)) else conf[self._n_asr % len(conf)]
        self._n_asr += 1
        info = wav_info(audio)
        return Transcription(
            text=text,
            lang=lang,
            confidence=float(c) if text else 0.0,
            segments=(text,) if text else (),
            audio_s=info[1] if info else None,
        )

    def translate_hop(
        self, texts: Sequence[str], *, source: str, target: str, style: str
    ) -> list[str]:
        self.calls.append(
            (
                "translate",
                {"texts": list(texts), "source": source, "target": target, "style": style},
            )
        )
        return [
            self.translations.get((source, target, t), f"[{source}>{target}] {t}") for t in texts
        ]

    def synthesize(
        self,
        text: str,
        *,
        lang: str,
        voice: str | None = None,
        response_format: str | None = None,
    ) -> Speech:
        """A silent WAV as long as the text suggests (always WAV, whatever the format asked)."""
        call: dict[str, Any] = {"text": text, "lang": lang, "voice": voice}
        if response_format is not None:
            call["response_format"] = response_format
        self.calls.append(("synthesize", call))
        seconds = round(0.2 + 0.06 * len(text), 2)
        return Speech(
            audio=silent_wav(seconds, self.sample_rate),
            text=text,
            lang=lang,
            sample_rate=self.sample_rate,
            audio_s=seconds,
        )

    def embed(self, texts: Sequence[str], *, kind: str = "document") -> list[list[float]]:
        if kind not in ("document", "query"):
            raise ValueError(f"kind must be 'document' or 'query', not {kind!r}")
        self.calls.append(("embed", {"texts": list(texts), "kind": kind}))
        return [self._vector(t) for t in texts]

    def _vector(self, text: str) -> list[float]:
        plain = "".join(
            c for c in unicodedata.normalize("NFD", text.lower()) if not unicodedata.combining(c)
        )
        vec = [0.0] * self.embedding_size
        for word in re.findall(r"\w+", plain):
            padded = f" {word} "
            for gram in [word, *(padded[i : i + 3] for i in range(len(padded) - 2))]:
                h = hashlib.sha256(gram.encode("utf-8")).digest()
                vec[int.from_bytes(h[:4], "big") % self.embedding_size] += 1.0 if h[4] & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in vec))
        if not norm:
            vec[0], norm = 1.0, 1.0
        return [round(x / norm, 6) for x in vec]
