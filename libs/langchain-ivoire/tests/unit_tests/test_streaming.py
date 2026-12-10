"""Streaming: PCM speech from the backends and the speaker, sentence-by-sentence chat replies."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx
import pytest
from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel,
    GenericFakeChatModel,
)
from langchain_core.messages import AIMessage, AIMessageChunk

from langchain_ivoire import (
    FakeBackend,
    IvoireConnectionError,
    IvoireSpeaker,
    IvoireUnsupportedError,
    IvoireUpstreamUnavailableError,
    OpenRouterBackend,
    RemoteBackend,
    Speech,
    SpeechChunk,
    with_language,
)
from langchain_ivoire._audio import read_audio, silent_wav
from langchain_ivoire.audio import chunks_to_speech, pcm_to_wav, to_audio_block, wav_to_pcm
from langchain_ivoire.exceptions import IvoireApprovalRequiredError
from tests.unit_tests._api_fixtures import problem

BASE = "https://api.example.test"
PCM = bytes(range(256)) * 40  # 10240 bytes = 5120 samples


class _Parts(httpx.SyncByteStream, httpx.AsyncByteStream):
    """A response body delivered in pieces (odd sizes on purpose), optionally breaking off."""

    def __init__(self, parts: list[bytes], fail: bool = False) -> None:
        self.parts, self.fail = parts, fail

    def __iter__(self) -> Iterator[bytes]:
        yield from self.parts
        if self.fail:
            raise httpx.ReadError("connection lost")

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for p in self.parts:
            yield p
        if self.fail:
            raise httpx.ReadError("connection lost")


def pcm_answer(
    parts: list[bytes], fail: bool = False, rate: str | None = "24000"
) -> httpx.Response:
    headers = {"content-type": "audio/pcm", "x-request-id": "req-s"}
    if rate:
        headers["x-sample-rate"] = rate
    return httpx.Response(200, headers=headers, stream=_Parts(parts, fail))


def backend(handler: Any, **kw: Any) -> tuple[RemoteBackend, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def wrapped(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        answer: httpx.Response = handler(req)
        return answer

    t = httpx.MockTransport(wrapped)
    be = RemoteBackend(
        base_url=BASE,
        client=httpx.Client(transport=t),
        async_client=httpx.AsyncClient(transport=t),
        backoff_factor=0.0,
        max_retries=2,
        **kw,
    )
    return be, seen


# ---- the remote stream --------------------------------------------------------------------------
def test_remote_stream_yields_whole_samples_in_order() -> None:
    be, seen = backend(lambda r: pcm_answer([PCM[:333], PCM[333:4001], PCM[4001:]]))
    chunks = list(be.synthesize_stream("Bla di like.", lang="bci", voice="male", chunk_ms=50))
    assert b"".join(c.audio for c in chunks) == PCM
    assert all(len(c.audio) % 2 == 0 for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert {c.sample_rate for c in chunks} == {24000} and chunks[0].lang == "bci"
    assert len(chunks[0].audio) == 2400 and chunks[0].audio_s == pytest.approx(0.05)
    assert seen[0].url.path == "/v1/audio/speech"
    assert json.loads(seen[0].content) == {
        "model": "abyshire/speak-baoule",
        "input": "Bla di like.",
        "response_format": "pcm",
        "voice": "male",
    }
    assert be.last_request_id == "req-s" and be.usage["characters"] == 12


async def test_remote_stream_async_and_default_sample_rate() -> None:
    be, _ = backend(lambda r: pcm_answer([PCM[:5001], PCM[5001:] + b"\x01"], rate=None))
    chunks = [c async for c in be.asynthesize_stream("Bla di like.", lang="bci")]
    assert b"".join(c.audio for c in chunks) == PCM  # the stray odd byte is dropped
    assert chunks[0].sample_rate == 24000


def test_remote_stream_retries_before_audio_and_reports_typed_errors() -> None:
    answers = [
        problem(503, "upstream_unavailable", **{"retry-after": "0"}),
        pcm_answer([PCM]),
    ]
    be, seen = backend(lambda r: answers.pop(0))
    assert b"".join(c.audio for c in be.synthesize_stream("a", lang="bci")) == PCM
    assert len(seen) == 2
    assert seen[0].headers["idempotency-key"] == seen[1].headers["idempotency-key"]

    down, seen2 = backend(lambda r: problem(503, "upstream_unavailable", **{"retry-after": "0"}))
    with pytest.raises(IvoireUpstreamUnavailableError):
        list(down.synthesize_stream("a", lang="bci"))
    assert len(seen2) == 3


async def test_a_stream_that_breaks_after_audio_started_is_not_retried() -> None:
    be, seen = backend(lambda r: pcm_answer([PCM], fail=True))
    got: list[SpeechChunk] = []
    with pytest.raises(IvoireConnectionError):
        for c in be.synthesize_stream("a", lang="bci", chunk_ms=20):
            got.append(c)
    assert got and len(seen) == 1
    with pytest.raises(IvoireConnectionError):
        async for _ in be.asynthesize_stream("a", lang="bci", chunk_ms=20):
            pass


def test_stream_through_openrouter_needs_an_approved_model() -> None:
    be = OpenRouterBackend(api_key="k")
    with pytest.raises(IvoireApprovalRequiredError):
        list(be.synthesize_stream("a", lang="bci"))


# ---- every backend can be streamed --------------------------------------------------------------
async def test_speaker_streams_from_any_backend(fake: FakeBackend) -> None:
    speaker = IvoireSpeaker(backend=fake, voice="konan")
    chunks = list(speaker.stream_speech("Bla di like.", chunk_ms=100))
    assert len(chunks) > 1 and all(c.sample_rate == 16000 for c in chunks)
    assert all(len(c.audio) == 3200 for c in chunks[:-1])
    assert fake.calls[-1] == (
        "synthesize",
        {"text": "Bla di like.", "lang": "bci", "voice": "male"},
    )
    again = [c async for c in speaker.astream_speech({"text": "Bla di like."}, chunk_ms=100)]
    assert [c.audio for c in again] == [c.audio for c in chunks]
    with pytest.raises(ValueError, match="nothing to say"):
        list(speaker.stream_speech("  "))


def test_chunks_join_into_a_wav(fake: FakeBackend) -> None:
    chunks = list(IvoireSpeaker(backend=fake).stream_speech("Bla di like."))
    speech = chunks_to_speech(chunks, text="Bla di like.")
    whole = fake.synthesize("Bla di like.", lang="bci")
    assert isinstance(speech, Speech) and speech.audio == whole.audio
    assert (speech.sample_rate, speech.audio_s, speech.lang) == (16000, whole.audio_s, "bci")
    with pytest.raises(ValueError, match="no audio"):
        chunks_to_speech([])
    odd = SpeechChunk(audio=b"\x00\x00", sample_rate=8000, lang="bci")
    with pytest.raises(ValueError, match="share"):
        chunks_to_speech([chunks[0], odd])


def test_a_backend_that_returns_no_wav_cannot_be_cut_into_pcm() -> None:
    class Mp3Only(FakeBackend):
        def synthesize(self, text: str, *, lang: str, **kw: Any) -> Speech:
            return Speech(audio=b"ID3...", text=text, lang=lang, media_type="audio/mpeg")

    with pytest.raises(IvoireUnsupportedError, match="audio/mpeg"):
        list(Mp3Only().synthesize_stream("a", lang="bci"))


def test_pcm_helpers_round_trip() -> None:
    wav = silent_wav(0.25, 8000)
    pcm, rate, channels, width = wav_to_pcm(wav)
    assert (rate, channels, width, len(pcm)) == (8000, 1, 2, 4000)
    assert pcm_to_wav(pcm, rate) == wav
    with pytest.raises(ValueError, match="not a PCM WAV"):
        wav_to_pcm(b"nope")


def test_transcriber_input_takes_inline_audio_blocks(wav: bytes) -> None:
    assert read_audio(to_audio_block(wav)) == (wav, None)
    assert (
        read_audio(
            {
                "type": "audio",
                "url": to_audio_block(wav)["base64"].join(["data:audio/wav;base64,", ""]),
            }
        )[0]
        == wav
    )
    with pytest.raises(ValueError, match="no inline audio"):
        read_audio({"type": "audio", "url": "https://example.test/a.wav"})
    with pytest.raises(ValueError, match="base64"):
        read_audio({"type": "audio", "base64": "***"})


# ---- the chat wrapper streams sentence by sentence ---------------------------------------------
def _fake() -> FakeBackend:
    return FakeBackend(
        translations={
            ("bci", "fra", "N tɛ, an ti sɛn?"): "Bonjour, comment allez-vous ?",
            ("fra", "bci", "Je vais bien."): "N liɛ yo'a kpa.",
            ("fra", "bci", "Merci beaucoup !"): "N yo kpa !",
            ("fra", "bci", "Et vous ?"): "Yɛ amun ?",
        }
    )


def test_chat_stream_yields_one_translated_sentence_per_chunk() -> None:
    fake = _fake()
    llm = GenericFakeChatModel(
        messages=iter([AIMessage("Je vais bien. Merci beaucoup ! Et vous ?")])
    )
    chat = with_language(llm, backend=fake)
    chunks = list(chat.stream("N tɛ, an ti sɛn?"))
    texts = [c.content for c in chunks if c.content]
    assert texts == ["N liɛ yo'a kpa.", " N yo kpa !", " Yɛ amun ?"]
    assert all(isinstance(c, AIMessageChunk) for c in chunks)
    last = next(c for c in chunks if "ivoire" in c.response_metadata)
    meta = last.response_metadata["ivoire"]
    assert meta["input_fra"] == "Bonjour, comment allez-vous ?"
    assert meta["output_fra"] == "Je vais bien. Merci beaucoup ! Et vous ?"
    assert set(meta["timings_ms"]) == {"translate_in", "llm", "translate_out", "total"}
    # one request per sentence, in order, so the first sentence does not wait for the last
    out_calls = [c[1]["texts"] for c in fake.calls if c[1].get("source") == "fra"]
    assert out_calls == [["Je vais bien."], ["Merci beaucoup !"], ["Et vous ?"]]


async def test_chat_astream_respects_max_sentences_and_cleans() -> None:
    fake = _fake()
    llm = GenericFakeChatModel(
        messages=iter([AIMessage("**Je vais bien.** Merci beaucoup ! Et vous ?")])
    )
    chat = with_language(llm, backend=fake, max_sentences=2)
    chunks = [c async for c in chat.astream("N tɛ, an ti sɛn?")]
    assert "".join(str(c.content) for c in chunks) == "N liɛ yo'a kpa. N yo kpa !"
    merged = chunks[0]
    for c in chunks[1:]:
        merged = merged + c
    meta = merged.response_metadata["ivoire"]
    assert meta["output_fra"] == "Je vais bien. Merci beaucoup !"
    assert meta["raw_output_fra"].startswith("**Je vais bien.**")
    # the next turn reuses the French of the streamed reply instead of translating it again
    assert chat._fra_cache["N liɛ yo'a kpa. N yo kpa !"] == "Je vais bien. Merci beaucoup !"


def test_chat_stream_works_with_a_model_that_does_not_stream_and_invoke_is_unchanged() -> None:
    fake = _fake()
    chat = with_language(FakeListChatModel(responses=["Je vais bien."]), backend=fake)
    assert "".join(str(c.content) for c in chat.stream("N tɛ, an ti sɛn?")) == "N liɛ yo'a kpa."
    out = chat.invoke("N tɛ, an ti sɛn?")
    assert out.content == "N liɛ yo'a kpa." and out.response_metadata["ivoire"]["lang"] == "bci"


def test_chat_stream_passes_tool_calls_through() -> None:
    class Calls(GenericFakeChatModel):
        def _stream(self, *a: Any, **k: Any) -> Any:
            from langchain_core.outputs import ChatGenerationChunk

            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {
                            "name": "meteo",
                            "args": '{"ville": "Bouaké"}',
                            "id": "c1",
                            "index": 0,
                            "type": "tool_call_chunk",
                        }
                    ],
                )
            )

    chat = with_language(Calls(messages=iter([])), backend=_fake())
    merged: Any = None
    for c in chat.stream("N tɛ, an ti sɛn?"):
        merged = c if merged is None else merged + c
    assert merged.content == ""
    assert merged.tool_calls[0]["name"] == "meteo" and merged.tool_calls[0]["args"] == {
        "ville": "Bouaké"
    }
