"""The public API of 0.1.0a3 keeps working: names, call signatures and the README's examples.

The lists below are a snapshot of the published release; they must only ever grow. The examples
are the ones the 0.1.0a3 README shows, run offline on the fake backend.
"""

from __future__ import annotations

import inspect
import warnings
from pathlib import Path
from typing import Any

import httpx
import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

import langchain_ivoire
from langchain_ivoire import (
    FakeBackend,
    IvoireAudioLoader,
    IvoireEmbeddings,
    IvoireLanguageMiddleware,
    IvoireSpeaker,
    IvoireSpeakTool,
    IvoireTranscriber,
    IvoireTranscribeTool,
    IvoireTranslateTool,
    IvoireTranslator,
    OpenRouterBackend,
    RemoteBackend,
    Speech,
    Transcription,
    Translation,
    create_voice_agent,
    get_backend,
    get_tools,
    with_language,
)
from langchain_ivoire import audio as audio_mod
from langchain_ivoire import backends as backends_mod
from langchain_ivoire import exceptions as exceptions_mod
from langchain_ivoire import tools as tools_mod
from langchain_ivoire import types as types_mod
from langchain_ivoire.audio import from_audio_block, to_audio_block
from tests.unit_tests._fakes import ToolCallingFake

PUBLISHED = {
    langchain_ivoire: (
        "LANGUAGES SUPPORTED_LANGUAGES FakeBackend IvoireAPIError IvoireApprovalRequiredError "
        "IvoireAudioLoader IvoireAuthenticationError IvoireBackend IvoireConfigError "
        "IvoireConnectionError IvoireDependencyError IvoireEmbeddings IvoireError "
        "IvoireIdempotencyConflictError IvoireInvalidRequestError IvoireLanguageChat "
        "IvoireLanguageMiddleware IvoireNotFoundError IvoirePermissionError IvoireRateLimitError "
        "IvoireServerError IvoireSpeakTool IvoireSpeaker IvoireTooLargeError IvoireTranscribeTool "
        "IvoireTranscriber IvoireTranslateTool IvoireTranslator IvoireUnsupportedError "
        "IvoireUnsupportedLanguageError IvoireUpstreamUnavailableError Language OpenRouterBackend "
        "Phrase PhraseMatch Phrasebook RemoteBackend Speech Transcription Translation "
        "VoiceAgentState __version__ create_voice_agent get_backend get_tools resolve_language "
        "sound_skeleton with_language"
    ),
    audio_mod: (
        "MAX_AUDIO_BYTES afetch_audio_url afrom_audio_block check_audio_url decode_base64_audio "
        "fetch_audio_url from_audio_block is_audio_block latest_audio_block to_audio_block"
    ),
    backends_mod: (
        "DEFAULT_BASE_URL OPENROUTER_BASE_URL STYLES BackendLike FakeBackend IvoireBackend "
        "OpenRouterBackend RemoteBackend get_backend pivot_path"
    ),
    tools_mod: (
        "IvoireSpeakTool IvoireTranscribeTool IvoireTranslateTool SpeakInput TranscribeInput "
        "TranslateInput get_tools"
    ),
    types_mod: "Speech Transcription Translation",
    exceptions_mod: (
        "IvoireAPIError IvoireApprovalRequiredError IvoireAuthenticationError IvoireConfigError "
        "IvoireConnectionError IvoireDependencyError IvoireError IvoireIdempotencyConflictError "
        "IvoireInvalidRequestError IvoireNotFoundError IvoirePermissionError "
        "IvoireRateLimitError IvoireServerError IvoireTooLargeError IvoireUnsupportedError "
        "IvoireUnsupportedLanguageError IvoireUpstreamUnavailableError"
    ),
}

# (callable, positional parameters in order, keyword parameters) as published in 0.1.0a3
SIGNATURES: list[tuple[Any, list[str], list[str]]] = [
    (
        RemoteBackend.__init__,
        ["self", "api_key", "base_url"],
        [
            "timeout",
            "max_retries",
            "backoff_factor",
            "max_backoff",
            "use_phrasebook",
            "client",
            "async_client",
            "style_aliases",
            "settings",
        ],
    ),
    (RemoteBackend.translate, ["self", "texts"], ["source", "target", "style"]),
    (RemoteBackend.transcribe, ["self", "audio"], ["lang"]),
    (RemoteBackend.synthesize, ["self", "text"], ["lang", "voice"]),
    (RemoteBackend.embed, ["self", "texts"], ["kind"]),
    (FakeBackend.synthesize, ["self", "text"], ["lang", "voice"]),
    (get_tools, ["lang", "backend"], ["include_speech"]),
    (get_backend, ["backend"], []),
    (
        with_language,
        ["llm", "lang"],
        [
            "style",
            "backend",
            "api_key",
            "base_url",
            "translator",
            "system_hint",
            "clean",
            "max_sentences",
        ],
    ),
    (
        IvoireTranslator.__init__,
        ["self", "lang"],
        ["source", "target", "style", "backend", "api_key", "base_url"],
    ),
    (IvoireSpeaker.__init__, ["self", "lang"], ["backend", "api_key", "base_url", "voice"]),
    (
        IvoireTranscriber.__init__,
        ["self", "lang"],
        ["backend", "api_key", "base_url", "low_confidence_threshold"],
    ),
]


@pytest.mark.parametrize("module", list(PUBLISHED), ids=lambda m: m.__name__)
def test_every_published_name_is_still_exported(module: Any) -> None:
    for name in PUBLISHED[module].split():
        assert name in module.__all__, f"{module.__name__}.{name} left __all__"
        assert hasattr(module, name), f"{module.__name__}.{name} is gone"


@pytest.mark.parametrize("case", SIGNATURES, ids=lambda c: c[0].__qualname__)
def test_published_signatures_still_bind(case: tuple[Any, list[str], list[str]]) -> None:
    fn, positional, keywords = case
    params = inspect.signature(fn).parameters
    assert list(params)[: len(positional)] == positional
    for name in keywords:
        assert name in params, f"{fn.__qualname__} lost {name!r}"
    for name, p in params.items():
        new = name not in positional and name not in keywords
        if new and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL):
            assert p.default is not p.empty, f"{fn.__qualname__}: new {name!r} needs a default"


def test_old_calls_raise_no_deprecation_warning(fake: FakeBackend, wav: bytes) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        IvoireTranslator(lang="bci", backend=fake).invoke("Bla di like.")
        IvoireSpeaker(lang="bci", backend=fake, voice="konan").invoke("Bla di like.")
        IvoireTranscriber(lang="bci", backend=fake).invoke(wav)
        get_tools("bci", fake, include_speech=True)


def test_a_backend_written_against_the_old_interface_still_works() -> None:
    class Mine(langchain_ivoire.IvoireBackend):
        name = "mine"

        def translate(  # type: ignore[override]
            self, texts: Any, *, source: str, target: str, style: str = "everyday"
        ) -> list[Translation]:
            return [Translation(text=t.upper(), source=source, target=target) for t in texts]

        def synthesize(  # type: ignore[override]
            self, text: str, *, lang: str, voice: str | None = None
        ) -> Speech:
            return FakeBackend().synthesize(text, lang=lang)

    mine = Mine()
    assert IvoireTranslator(backend=mine).invoke("abc").text == "ABC"
    assert IvoireTranslator(backend=mine).batch(["a", "b"])[1].text == "B"
    assert IvoireSpeaker(backend=mine).invoke("abc").audio
    assert list(IvoireSpeaker(backend=mine).stream_speech("abc"))


# ---- the README of 0.1.0a3, example by example --------------------------------------------------
def test_readme_transcriber(fake: FakeBackend, wav: bytes, tmp_path: Path) -> None:
    path = tmp_path / "come_and_eat.wav"
    path.write_bytes(wav)
    asr = IvoireTranscriber(lang="bci", backend=fake)
    for given in (str(path), wav, {"audio": wav}):
        t = asr.invoke(given)
        assert isinstance(t, Transcription)
        assert (t.text, t.low_confidence) == ("bla di like", False) and t.confidence is not None


def test_readme_translator(fake: FakeBackend) -> None:
    to_fr = IvoireTranslator(lang="bci", backend=fake)
    to_bci = IvoireTranslator(
        lang="bci", source="fra", target="bci", style="everyday", backend=fake
    )
    to_en = IvoireTranslator(lang="bci", source="bci", target="eng", backend=fake)
    assert to_fr.invoke("Bla di like.").text == "Venez manger."
    assert to_bci.invoke("Venez manger.").text == "Bla di like."
    r = to_en.invoke("Bla di like.")
    assert (r.text, r.via) == (
        "Come and eat.",
        (("fra", "Venez manger."), ("eng", "Come and eat.")),
    )


def test_readme_translate_then_speak(fake: FakeBackend, tmp_path: Path) -> None:
    say_in_baoule = IvoireTranslator(
        lang="bci", source="fra", target="bci", backend=fake
    ) | IvoireSpeaker(lang="bci", backend=fake)
    speech = say_in_baoule.invoke("Venez manger.")
    saved = speech.save(tmp_path / "venez_manger.wav")
    assert speech.text == "Bla di like." and saved.read_bytes()[:4] == b"RIFF"


def test_readme_middleware_agent(fake: FakeBackend) -> None:
    def get_weather(city: str) -> str:
        """The weather in a city."""
        return "soleil"

    model = ToolCallingFake(messages=iter([AIMessage("Je vais bien, merci.")]))
    agent = create_agent(
        model,
        tools=[get_weather],
        middleware=[IvoireLanguageMiddleware("bci", max_sentences=2, backend=fake)],
    )
    out = agent.invoke({"messages": [{"role": "user", "content": "N tɛ, an ti sɛn?"}]})
    assert out["messages"][-1].content == "N liɛ yo'a kpa, n yo."
    assert out["messages"][-1].additional_kwargs["ivoire"]["fra"] == "Je vais bien, merci."


def test_readme_with_language(fake: FakeBackend) -> None:
    chat = with_language(
        FakeListChatModel(responses=["Je vais bien, merci."]), lang="bci", backend=fake
    )
    reply = chat.invoke("N tɛ, an ti sɛn?")
    assert reply.content == "N liɛ yo'a kpa, n yo."
    meta = reply.response_metadata["ivoire"]
    assert {"input_fra", "output_fra", "timings_ms"} <= set(meta)
    assert chat.invoke([HumanMessage("N tɛ, an ti sɛn?")]).content == reply.content


def test_readme_voice_agent(fake: FakeBackend, wav: bytes, phrasebook_path: Path) -> None:
    llm = FakeListChatModel(responses=["Je vais bien, merci."])
    agent = create_voice_agent(
        llm, lang="bci", phrasebook=phrasebook_path, checkpointer=InMemorySaver(), backend=fake
    )
    out = agent.invoke(
        {"audio": to_audio_block(wav)}, {"configurable": {"thread_id": "family-call"}}
    )
    assert {"transcript", "user_fra", "reply_fra", "reply"} <= set(out)
    assert from_audio_block(out["reply_audio"])[:4] == b"RIFF"


def test_readme_audio_loader(fake: FakeBackend, wav: bytes, tmp_path: Path) -> None:
    (tmp_path / "a.wav").write_bytes(wav)
    docs = IvoireAudioLoader(str(tmp_path), lang="bci", backend=fake).load()
    assert docs[0].page_content == "bla di like"
    assert {"source", "duration", "confidence", "lang"} <= set(docs[0].metadata)


def test_readme_backend_options(monkeypatch: pytest.MonkeyPatch) -> None:
    remote = IvoireTranscriber(lang="bci", api_key="k", base_url="https://api.abyshire.ci")
    assert isinstance(remote.backend, RemoteBackend)
    assert remote.backend.base_url == "https://api.abyshire.ci"
    assert isinstance(IvoireTranscriber(lang="bci", backend="fake").backend, FakeBackend)

    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    via = IvoireTranslator(source="fra", target="bci", backend="openrouter")
    assert isinstance(via.backend, OpenRouterBackend)

    monkeypatch.setenv("IVOIRE_API_KEY", "k")
    api = OpenRouterBackend(base_url="https://api.abyshire.ci")
    assert isinstance(IvoireSpeaker(backend=api).backend, OpenRouterBackend)
    assert isinstance(IvoireEmbeddings().backend, OpenRouterBackend)


def test_keyless_backends_on_a_private_server_or_a_custom_client_still_send() -> None:
    """Building a backend without a key never fails, and a self-hosted server needs none."""
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json={"status": "ok"})

    RemoteBackend()  # no key, no error at construction
    lan = RemoteBackend(
        base_url="http://ivoire.example.test:8090",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert lan.health() == {"status": "ok"} and "authorization" not in seen[0].headers


def test_tools_keep_their_names_and_arguments(fake: FakeBackend) -> None:
    tr, asr, tts = (
        IvoireTranslateTool(lang="bci", backend=fake),
        IvoireTranscribeTool(lang="bci", backend=fake),
        IvoireSpeakTool(lang="bci", backend=fake, voice="konan"),
    )
    assert [t.name for t in (tr, asr, tts)] == [
        "ivoire_translate",
        "ivoire_transcribe",
        "ivoire_speak",
    ]
    assert tr.invoke({"text": "Bla di like."}) == "Venez manger."
    assert tr._run("Bla di like.", "bci", "fra") == "Venez manger."
    assert tts.response_format == "content_and_artifact"
