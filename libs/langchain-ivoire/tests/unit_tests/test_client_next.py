"""The remote client: fast translator, one-request speech, formats, quota, usage, missing key."""

from __future__ import annotations

import base64
import json
import logging
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from langchain_ivoire import (
    IvoireAuthenticationError,
    IvoireConfigError,
    IvoireRateLimitError,
    IvoireServerError,
    IvoireSpeaker,
    IvoireTranscriber,
    IvoireTranslator,
    OpenRouterBackend,
    RateLimit,
    RemoteBackend,
)
from langchain_ivoire._audio import silent_wav
from langchain_ivoire.backends.remote import FAST_TRANSLATE_MODEL, resolve_translate_model
from tests.unit_tests._api_fixtures import LISTEN, problem, translate_body, tts
from tests.unit_tests.test_api_contract import validate

SECRET = "sk-test-NEVER-PRINT-ME"
BASE = "https://api.example.test"
WAV = silent_wav(0.5, 16000)
Handler = Callable[[httpx.Request], httpx.Response]


def make(handler: Handler, **kw: Any) -> tuple[RemoteBackend, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def wrapped(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return handler(req)

    transport = httpx.MockTransport(wrapped)
    opts: dict[str, Any] = {"backoff_factor": 0.0, "max_retries": 2, "base_url": BASE, **kw}
    be = RemoteBackend(
        client=httpx.Client(transport=transport),
        async_client=httpx.AsyncClient(transport=transport),
        **opts,
    )
    return be, seen


def translating(req: httpx.Request) -> httpx.Response:
    body = json.loads(req.content)
    return httpx.Response(
        200,
        headers={"x-request-id": "req-1", "x-ratelimit-limit": "60", "x-ratelimit-remaining": "59"},
        json=translate_body(
            [f"<{t}>" for t in body["texts"]], source=body["source"], target=body["target"]
        ),
    )


# ---- a missing key ------------------------------------------------------------------------------
def test_hosted_api_without_a_key_fails_before_any_request() -> None:
    be = RemoteBackend()  # the hosted API, its own HTTP client, no key in the environment
    with pytest.raises(IvoireAuthenticationError, match="IVOIRE_API_KEY") as e:
        be.translate(["Bla di like."], source="bci", target="fra")
    assert e.value.code == "missing_api_key" and e.value.status_code is None
    assert "no request was sent" in str(e.value) and "backend='fake'" in str(e.value)


async def test_hosted_api_without_a_key_fails_fast_async() -> None:
    with pytest.raises(IvoireAuthenticationError, match="IVOIRE_API_KEY"):
        await RemoteBackend().atranslate(["Bla di like."], source="bci", target="fra")
    with pytest.raises(IvoireAuthenticationError):
        async for _ in RemoteBackend().asynthesize_stream("Bla di like.", lang="bci"):
            pass


def test_missing_key_check_spares_public_routes_other_servers_and_custom_clients() -> None:
    hosted = RemoteBackend()
    hosted._require_key("/health", True)
    hosted._require_key("/v1/models", True)
    hosted._require_key("/v1/translate", False)  # a caller-supplied client may add credentials
    RemoteBackend(base_url="http://ivoire.example.test:8090")._require_key("/v1/translate", True)
    RemoteBackend(api_key=SECRET)._require_key("/v1/translate", True)
    with pytest.raises(IvoireAuthenticationError, match=r"OPENROUTER_API_KEY|IVOIRE_API_KEY"):
        OpenRouterBackend(base_url="https://api.abyshire.ci").translate(
            ["a"], source="fra", target="bci"
        )


# ---- quota and usage ----------------------------------------------------------------------------
def test_rate_limit_headers_are_kept() -> None:
    be, _ = make(translating)
    before = be.rate_limit
    be.translate(["a"], source="bci", target="fra")
    quota = be.rate_limit
    assert before is None and quota is not None
    assert quota == RateLimit(limit=60, remaining=59)
    assert not quota.exhausted and RateLimit(limit=60, remaining=0).exhausted


def test_rate_limit_error_carries_the_quota() -> None:
    def limited(req: httpx.Request) -> httpx.Response:
        return problem(
            429,
            "rate_limited",
            **{"retry-after": "7", "x-ratelimit-limit": "60", "x-ratelimit-remaining": "0"},
        )

    be, seen = make(limited, max_retries=1)
    with pytest.raises(IvoireRateLimitError) as e:
        be.translate(["a"], source="bci", target="fra")
    assert (e.value.retry_after, e.value.limit, e.value.remaining) == (7.0, 60, 0)
    assert len(seen) == 2 and be.rate_limit is not None and be.rate_limit.exhausted


def test_usage_totals_add_up_and_reset() -> None:
    def server(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/translate"):
            return translating(req)
        if req.url.path.endswith("/listen_bci"):
            return httpx.Response(200, json=LISTEN)
        return httpx.Response(
            200, json={**tts("Bla di like."), "audio_b64": base64.b64encode(WAV).decode()}
        )

    be, _ = make(server)
    be.translate(["abc", "de"], source="bci", target="fra")
    be.transcribe(WAV, lang="bci")
    be.synthesize("Bla di like.", lang="bci")
    assert be.usage["requests"] == 3
    assert be.usage["segments"] == 2
    assert be.usage["characters"] == len("<abc><de>") + 12 + 12
    assert be.usage["audio_seconds"] == 1.2
    assert be.reset_usage()["requests"] == 3 and be.usage == {}


# ---- the fast translator ------------------------------------------------------------------------
def test_translate_model_names() -> None:
    assert resolve_translate_model(None) is None
    assert resolve_translate_model("default") is None
    assert resolve_translate_model("Mini") == FAST_TRANSLATE_MODEL
    assert resolve_translate_model("fast") == FAST_TRANSLATE_MODEL
    assert resolve_translate_model("vendor/other") == "vendor/other"
    with pytest.raises(IvoireConfigError):
        resolve_translate_model(" ")


def test_default_translator_sends_no_model_field() -> None:
    be, seen = make(translating)
    be.translate(["a"], source="fra", target="bci")
    assert "model" not in json.loads(seen[0].content)


def test_fast_translator_is_sent_and_matches_the_contract() -> None:
    be, seen = make(translating, translate_model="mini")
    out = be.translate(["Venez manger."], source="fra", target="bci")
    body = json.loads(seen[0].content)
    assert body["model"] == FAST_TRANSLATE_MODEL and out[0].text == "<Venez manger.>"
    validate(body, "components", "schemas", "TranslateRequest")


def test_fast_translator_gives_way_to_the_default_for_english() -> None:
    be, seen = make(translating, translate_model="mini")
    be.translate(["Come and eat."], source="eng", target="bci")
    assert "model" not in json.loads(seen[0].content)


async def test_translator_component_chooses_the_model_per_instance() -> None:
    be, seen = make(translating)
    fast = IvoireTranslator(source="fra", target="bci", backend=be, model="mini")
    plain = IvoireTranslator(source="fra", target="bci", backend=be)
    fast.invoke("a")
    await fast.ainvoke("b")
    plain.invoke("c")
    fast.translate_texts(["d"])
    sent = [json.loads(r.content).get("model") for r in seen]
    assert sent == [FAST_TRANSLATE_MODEL, FAST_TRANSLATE_MODEL, None, FAST_TRANSLATE_MODEL]
    assert "model='mini'" in repr(fast) and "model=" not in repr(plain)
    with pytest.raises(ValueError, match="model"):
        IvoireTranslator(backend=be, model="")


def test_openai_compatible_backend_takes_the_model_too() -> None:
    seen: list[httpx.Request] = []

    def chat(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(
            200,
            json={
                "model": json.loads(req.content)["model"],
                "choices": [{"message": {"role": "assistant", "content": "Bla di like."}}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 5, "total_tokens": 9},
            },
        )

    be = OpenRouterBackend(
        api_key=SECRET, base_url=BASE, client=httpx.Client(transport=httpx.MockTransport(chat))
    )
    IvoireTranslator(source="fra", target="bci", backend=be, model="mini").invoke("Venez manger.")
    IvoireTranslator(source="eng", target="bci", backend=be, model="mini").invoke("Come and eat.")
    models = [json.loads(r.content)["model"] for r in seen]
    assert models == [FAST_TRANSLATE_MODEL, "abyshire/translate-baoule"]
    assert be.usage["total_tokens"] == 18


# ---- speech: one request, other formats ---------------------------------------------------------
def test_speech_comes_back_in_one_request_when_the_server_inlines_it() -> None:
    def server(req: httpx.Request) -> httpx.Response:
        body = tts(json.loads(req.content)["bci"])
        del body["audio_url"]
        return httpx.Response(200, json={**body, "audio_b64": base64.b64encode(WAV).decode()})

    be, seen = make(server)
    s = IvoireSpeaker(backend=be).invoke("Bla di like.")
    assert len(seen) == 1 and seen[0].url.params["b64"] == "1"
    assert s.audio == WAV and s.sample_rate == 16000 and s.media_type == "audio/wav"


def test_speech_falls_back_to_the_audio_url() -> None:
    def server(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, content=WAV, headers={"content-type": "audio/wav"})
        return httpx.Response(200, json=tts(json.loads(req.content)["bci"]))

    be, seen = make(server)
    assert be.synthesize("Bla di like.", lang="bci").audio == WAV
    assert [r.method for r in seen] == ["POST", "GET"]

    plain, seen2 = make(server, inline_audio=False)
    plain.synthesize("Bla di like.", lang="bci")
    assert "b64" not in seen2[0].url.params


def test_inline_audio_that_is_not_base64_is_a_server_error() -> None:
    be, _ = make(lambda r: httpx.Response(200, json={**tts("a"), "audio_b64": "not base64!"}))
    with pytest.raises(IvoireServerError, match="base64"):
        be.synthesize("a", lang="bci")


@pytest.mark.parametrize(("fmt", "ctype"), [("mp3", "audio/mpeg"), ("opus", "audio/ogg")])
async def test_other_formats_use_the_speech_route(fmt: str, ctype: str) -> None:
    def server(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b"\x00encoded",
            headers={
                "content-type": ctype,
                "x-usage-characters": "12",
                "x-usage-audio-seconds": "0.8",
                "x-request-id": "req-9",
            },
        )

    be, seen = make(server)
    speaker = IvoireSpeaker(backend=be, voice="konan", response_format=fmt.upper())
    s = speaker.invoke("Bla di like.")
    again = await speaker.ainvoke("Bla di like.")
    assert seen[0].url.path == "/v1/audio/speech"
    body = json.loads(seen[0].content)
    assert body == {
        "model": "abyshire/speak-baoule",
        "input": "Bla di like.",
        "response_format": fmt,
        "voice": "male",
    }
    validate(body, "components", "schemas", "SpeechRequest")
    assert s.media_type == ctype and s.audio == b"\x00encoded" and s.audio_s == 0.8
    assert s.metadata == {
        "model": "abyshire/speak-baoule",
        "format": fmt,
        "usage": {"audio_seconds": 0.8, "characters": 12},
        "request_id": "req-9",
    }
    assert again.audio == s.audio and be.usage["characters"] == 24


def test_unknown_format_and_non_audio_answers() -> None:
    be, seen = make(lambda r: httpx.Response(200, json={"oops": True}))
    with pytest.raises(ValueError, match="response_format"):
        be.synthesize("a", lang="bci", response_format="aac")
    assert not seen
    with pytest.raises(IvoireServerError, match="not answered with audio"):
        be.synthesize("a", lang="bci", response_format="mp3")
    assert IvoireSpeaker(backend=be, response_format="wav").response_format is None
    with pytest.raises(ValueError, match="response_format"):
        IvoireSpeaker(backend=be, response_format=" ")


# ---- speech recognition without server-side translations ---------------------------------------
async def test_transcription_can_skip_the_server_translations() -> None:
    def server(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={**LISTEN, "fra": "", "eng": "", "request_id": "req-3"})

    be, seen = make(server, transcribe_translations=False)
    t = IvoireTranscriber(backend=be).invoke(WAV)
    await IvoireTranscriber(backend=be).ainvoke(WAV)
    assert [r.url.params.get("translate") for r in seen] == ["0", "0"]
    assert t.text == "bla de le kɛ" and t.metadata["request_id"] == "req-3"

    default, seen2 = make(server)
    default.transcribe(WAV, lang="bci")
    assert "translate" not in seen2[0].url.params


# ---- timeouts and logging -----------------------------------------------------------------------
def test_timeout_accepts_an_httpx_timeout() -> None:
    be = RemoteBackend(api_key=SECRET, timeout=httpx.Timeout(30.0, connect=2.0))
    assert be.client.timeout.connect == 2.0 and be.client.timeout.read == 30.0
    be.close()


def test_timeouts_say_so() -> None:
    def slow(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=req)

    be, _ = make(slow, max_retries=0)
    with pytest.raises(Exception, match=r"cannot reach https://api\.example\.test.*timed out"):
        be.health()


def test_debug_log_names_the_request_but_never_the_key(caplog: pytest.LogCaptureFixture) -> None:
    be, _ = make(translating, api_key=SECRET)
    with caplog.at_level(logging.DEBUG, logger="langchain_ivoire"):
        be.translate(["a secret sentence"], source="bci", target="fra")
    (line,) = [r.getMessage() for r in caplog.records]
    assert line.startswith("POST /v1/translate -> 200 in ") and "request id req-1" in line
    assert SECRET not in caplog.text and "a secret sentence" not in caplog.text
