"""Text -> speech (WAV bytes) in an Ivorian language."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from typing import Any, Union

from langchain_core.runnables import Runnable, RunnableConfig

from langchain_ivoire._base import BackendComponent
from langchain_ivoire.backends import BackendLike
from langchain_ivoire.types import Speech, SpeechChunk, Translation

__all__ = ["VOICES", "IvoireSpeaker", "SpeakerInput"]

VOICES = {"kouassi": "female", "konan": "male", "akissi": "female"}
"""The voice names and the API voice ids they stand for: Kouassi (the default voice) and Konan.
``"akissi"`` is a deprecated alias of Kouassi; the ids ``"female"`` and ``"male"`` are also accepted."""

SpeakerInput = Union[str, Translation, "dict[str, Any]"]
"""Text in ``lang``, a :class:`Translation` into ``lang``, or ``{"text": ...}``."""


class IvoireSpeaker(BackendComponent, Runnable[SpeakerInput, Speech]):
    """Speak text in ``lang``; returns a :class:`Speech` with WAV bytes.

    ``voice``: ``None`` (the default voice, Kouassi), ``"kouassi"`` (Kouassi) or ``"konan"`` (Konan).
    The deprecated alias ``"akissi"`` (= Kouassi) and the older ids ``"female"`` and ``"male"`` are also
    accepted.
    Unknown names are rejected by the API (HTTP 400).

    ``response_format``: ``None`` (WAV), or ``"mp3"``, ``"opus"`` or ``"flac"`` where the backend can
    encode them (the remote API can); ``Speech.media_type`` says what came back.

    :meth:`stream_speech` and :meth:`astream_speech` yield the audio as PCM chunks while it is
    being synthesised, so playback can start before the clip is finished.

    Example:
        .. code-block:: python

            from langchain_ivoire import IvoireSpeaker, IvoireTranslator

            say = IvoireTranslator(lang="bci", source="fra", target="bci") | IvoireSpeaker(lang="bci")
            say.invoke("Venez manger.").save("venez.wav")

            for chunk in IvoireSpeaker(lang="bci").stream_speech("Bla di like."):
                player.write(chunk.audio)   # 16-bit mono PCM at chunk.sample_rate
    """

    def __init__(
        self,
        lang: str = "bci",
        *,
        backend: BackendLike = None,
        api_key: str | None = None,
        base_url: str | None = None,
        voice: str | None = None,
        response_format: str | None = None,
    ) -> None:
        self._setup(lang, backend, api_key, base_url)
        self.name = "ivoire_speaker"
        if response_format is not None and (
            not isinstance(response_format, str) or not response_format.strip()
        ):
            raise ValueError("response_format must be a non-empty string or None")
        fmt = response_format.strip().lower() if response_format is not None else None
        self.response_format = None if fmt == "wav" else fmt
        if voice is not None and (not isinstance(voice, str) or not voice.strip()):
            raise ValueError("voice must be a non-empty string or None")
        self.voice = voice.strip().lower() if voice is not None else None

    def _voice_kw(self) -> dict[str, Any]:
        # only when chosen: custom backends written before voices existed keep working. Names are sent
        # as the API's voice ids (kouassi -> female, konan -> male), which every API version accepts.
        if self.voice is None:
            return {}
        return {"voice": VOICES.get(self.voice, self.voice)}

    def _speech_kw(self) -> dict[str, Any]:
        kw = self._voice_kw()
        if self.response_format is not None:
            kw["response_format"] = self.response_format
        return kw

    def _say(self, input: SpeakerInput) -> str:
        text = self._text(input).strip()
        if not text:
            raise ValueError("nothing to say (empty text)")
        return text

    def _text(self, input: SpeakerInput) -> str:
        if isinstance(input, str):
            return input
        if isinstance(input, Translation):
            if input.target != self.lang:
                raise ValueError(
                    f"this speaker speaks {self.lang!r} but the translation is into {input.target!r}"
                )
            return input.text
        if isinstance(input, dict) and "text" in input:
            return str(input["text"])
        raise TypeError(f"unsupported speaker input: {type(input).__name__}")

    def _speak(self, input: SpeakerInput) -> Speech:
        text = self._text(input).strip()
        if not text:
            raise ValueError("nothing to say (empty text)")
        return self.backend.synthesize(text, lang=self.lang, **self._speech_kw())

    async def _aspeak(self, input: SpeakerInput) -> Speech:
        text = self._text(input).strip()
        if not text:
            raise ValueError("nothing to say (empty text)")
        return await self.backend.asynthesize(text, lang=self.lang, **self._speech_kw())

    def invoke(
        self, input: SpeakerInput, config: RunnableConfig | None = None, **kwargs: Any
    ) -> Speech:
        return self._call_with_config(self._speak, input, config)

    async def ainvoke(
        self, input: SpeakerInput, config: RunnableConfig | None = None, **kwargs: Any
    ) -> Speech:
        return await self._acall_with_config(self._aspeak, input, config)

    # ---- streaming ---------------------------------------------------------------------------
    def stream_speech(self, input: SpeakerInput, *, chunk_ms: int = 200) -> Iterator[SpeechChunk]:
        """Speak ``input`` and yield PCM chunks (16-bit, mono) as they are synthesised.

        Each :class:`~langchain_ivoire.types.SpeechChunk` holds whole samples and its
        ``sample_rate``. ``chunk_ms`` is the length of a chunk in milliseconds. Join chunks into a
        WAV with :func:`langchain_ivoire.audio.chunks_to_speech`.
        """
        text = self._say(input)
        yield from self.backend.synthesize_stream(
            text, lang=self.lang, chunk_ms=chunk_ms, **self._voice_kw()
        )

    async def astream_speech(
        self, input: SpeakerInput, *, chunk_ms: int = 200
    ) -> AsyncIterator[SpeechChunk]:
        text = self._say(input)
        async for chunk in self.backend.asynthesize_stream(
            text, lang=self.lang, chunk_ms=chunk_ms, **self._voice_kw()
        ):
            yield chunk
