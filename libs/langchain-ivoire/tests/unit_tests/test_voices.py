"""The ``voice`` option of the speaker and the speak tool (default voice unchanged when it is not set)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from langchain_ivoire import IvoireSpeaker
from langchain_ivoire._audio import silent_wav
from langchain_ivoire.backends import IvoireBackend, OpenRouterBackend, RemoteBackend
from langchain_ivoire.backends.fake import FakeBackend
from langchain_ivoire.tools import IvoireSpeakTool
from langchain_ivoire.types import Speech

GATEWAY = "https://api.abyshire.ci/v1"


def _remote(seen: list[httpx.Request]) -> RemoteBackend:
    def h(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        if req.url.path.endswith("/tts_bci"):
            return httpx.Response(
                200, json={"bci": "x", "audio_url": "/audio/abc.wav", "audio_s": 0.5}
            )
        return httpx.Response(
            200, content=silent_wav(0.5, 16000), headers={"content-type": "audio/wav"}
        )

    t = httpx.MockTransport(h)
    return RemoteBackend(
        api_key="k",
        base_url="https://example.test",
        client=httpx.Client(transport=t),
        async_client=httpx.AsyncClient(transport=t),
    )


def _openrouter(seen: list[httpx.Request], **kw: Any) -> OpenRouterBackend:
    def h(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(
            200, content=silent_wav(0.5, 16000), headers={"content-type": "audio/wav"}
        )

    t = httpx.MockTransport(h)
    return OpenRouterBackend(
        api_key="k",
        base_url=GATEWAY,
        client=httpx.Client(transport=t),
        async_client=httpx.AsyncClient(transport=t),
        **kw,
    )


def test_remote_sends_voice_only_when_chosen() -> None:
    seen: list[httpx.Request] = []
    be = _remote(seen)
    IvoireSpeaker(backend=be).invoke("Akwaba.")
    IvoireSpeaker(backend=be, voice="Male").invoke("Akwaba.")
    bodies = [json.loads(r.content) for r in seen if r.url.path.endswith("/tts_bci")]
    assert bodies == [{"bci": "Akwaba."}, {"bci": "Akwaba.", "voice": "male"}]


async def test_remote_async_voice() -> None:
    seen: list[httpx.Request] = []
    await IvoireSpeaker(backend=_remote(seen), voice="female").ainvoke("Akwaba.")
    assert json.loads(seen[0].content) == {"bci": "Akwaba.", "voice": "female"}


def test_openrouter_voice_overrides_backend_default() -> None:
    seen: list[httpx.Request] = []
    be = _openrouter(seen)
    IvoireSpeaker(backend=be).invoke("Akwaba.")
    IvoireSpeaker(backend=be, voice="male").invoke("Akwaba.")
    assert [json.loads(r.content)["voice"] for r in seen] == ["default", "male"]


def test_speak_tool_voice_field_and_schema() -> None:
    fake = FakeBackend()
    tool = IvoireSpeakTool(backend=fake, voice="male")
    tool.invoke({"text": "Akwaba."})
    assert fake.calls[-1] == ("synthesize", {"text": "Akwaba.", "lang": "bci", "voice": "male"})
    IvoireSpeakTool(backend=fake).invoke({"text": "Akwaba."})
    assert fake.calls[-1][1]["voice"] is None
    assert (
        "voice" not in tool.tool_call_schema.model_json_schema()["properties"]
    )  # not the model's choice


def test_backend_written_before_voices_still_works() -> None:
    class Old(IvoireBackend):
        name = "old"

        def synthesize(  # type: ignore[override]  # no voice parameter
            self, text: str, *, lang: str
        ) -> Speech:
            return Speech(audio=silent_wav(0.1), text=text, lang=lang)

    assert IvoireSpeaker(backend=Old()).invoke("Akwaba.").text == "Akwaba."
    with pytest.raises(TypeError):
        IvoireSpeaker(backend=Old(), voice="male").invoke("Akwaba.")


def test_empty_voice_rejected() -> None:
    with pytest.raises(ValueError):
        IvoireSpeaker(backend=FakeBackend(), voice=" ")


def test_voice_names_map_to_api_ids() -> None:
    seen: list[httpx.Request] = []
    be = _remote(seen)
    for v in ("kouassi", "Konan", " KONAN ", "KOUASSI", "female", "male", "akissi", "Akissi"):
        IvoireSpeaker(backend=be, voice=v).invoke("Akwaba.")
    sent = [json.loads(r.content)["voice"] for r in seen if r.url.path.endswith("/tts_bci")]
    assert sent == ["female", "male", "male", "female", "female", "male", "female", "female"]


def test_openrouter_voice_names() -> None:
    seen: list[httpx.Request] = []
    be = _openrouter(seen)
    IvoireSpeaker(backend=be, voice="konan").invoke("Akwaba.")
    IvoireSpeaker(backend=be, voice="kouassi").invoke("Akwaba.")
    IvoireSpeaker(backend=be, voice="akissi").invoke("Akwaba.")
    assert [json.loads(r.content)["voice"] for r in seen] == ["male", "female", "female"]


def test_speak_tool_voice_names() -> None:
    fake = FakeBackend()
    IvoireSpeakTool(backend=fake, voice="Konan").invoke({"text": "Akwaba."})
    assert fake.calls[-1][1]["voice"] == "male"
    IvoireSpeakTool(backend=fake, voice="kouassi").invoke({"text": "Akwaba."})
    assert fake.calls[-1][1]["voice"] == "female"
    IvoireSpeakTool(backend=fake, voice="akissi").invoke({"text": "Akwaba."})
    assert fake.calls[-1][1]["voice"] == "female"


def test_unknown_voice_name_passed_to_api() -> None:
    seen: list[httpx.Request] = []
    IvoireSpeaker(backend=_remote(seen), voice="kofi").invoke("Akwaba.")
    assert json.loads(seen[0].content)["voice"] == "kofi"  # the API answers 400
