"""LangChain tools for agents: translate, transcribe a recording, speak a text, look up a checked
phrase, and ask what the service supports. :class:`IvoireToolkit` builds the set for an agent.

Security: the transcribe tool never reads local files. It takes audio as base64, a standard audio
content block, or a public ``http``/``https`` URL, or (inside a LangGraph/``create_agent`` agent)
the most recent audio block the user sent in the conversation.

Errors: by default a failed call raises, as any Python call would. With ``handle_errors=True``
(the toolkit's default) the failure comes back to the model as a short tool message instead
("rate limited, retry in about 12 s"), so the agent can react and the run goes on.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated, Any

from langchain_core.callbacks import AsyncCallbackManagerForToolRun, CallbackManagerForToolRun
from langchain_core.messages.content import AudioContentBlock
from langchain_core.tools import BaseTool, BaseToolkit, InjectedToolArg, ToolException
from langchain_core.tools.base import ArgsSchema
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from langchain_ivoire._base import make_backend
from langchain_ivoire._languages import resolve_language, resolve_text_language
from langchain_ivoire.audio import (
    MAX_AUDIO_BYTES,
    afetch_audio_url,
    decode_base64_audio,
    fetch_audio_url,
    from_audio_block,
    is_audio_block,
    latest_audio_block,
    to_audio_block,
)
from langchain_ivoire.backends import STYLES, IvoireBackend
from langchain_ivoire.exceptions import IvoireError, IvoireRateLimitError
from langchain_ivoire.phrasebook import Phrasebook, PhrasebookLike
from langchain_ivoire.speaker import IvoireSpeaker
from langchain_ivoire.transcriber import IvoireTranscriber
from langchain_ivoire.translator import IvoireTranslator

__all__ = [
    "IvoireLanguagesTool",
    "IvoirePhrasebookTool",
    "IvoireSpeakTool",
    "IvoireToolkit",
    "IvoireTranscribeTool",
    "IvoireTranslateTool",
    "LanguagesInput",
    "PhrasebookInput",
    "SpeakInput",
    "TranscribeInput",
    "TranslateInput",
    "get_tools",
]


class TranslateInput(BaseModel):
    text: str = Field(description="The text to translate.")
    source_lang: str = Field(
        default="bci", description="Language of the text: 'bci' (Baoulé), 'fra' or 'eng'."
    )
    target_lang: str = Field(
        default="fra", description="Language to translate into: 'bci' (Baoulé), 'fra' or 'eng'."
    )
    style: str | None = Field(
        default=None,
        description=(
            "Optional register: 'everyday' (ordinary speech, the default), 'tale' (storytelling) "
            "or 'formal' (official or solemn texts). Leave it out unless the register matters."
        ),
    )


class TranscribeInput(BaseModel):
    audio_url: str | None = Field(
        default=None,
        description="Public http(s) URL of a recording (wav, mp3, ogg, webm, m4a, flac).",
    )
    audio_base64: str | None = Field(
        default=None, description="The recording itself, base64-encoded."
    )
    audio: dict[str, Any] | None = Field(
        default=None,
        description="A standard audio content block ({'type': 'audio', 'base64'|'url': ...}).",
    )
    runtime: Annotated[Any, InjectedToolArg()] = None
    """Injected by LangGraph's ToolNode (``ToolRuntime``); never shown to the model."""


class SpeakInput(BaseModel):
    text: str = Field(description="Text to speak aloud, written in the Ivorian language.")


class PhrasebookInput(BaseModel):
    query: str = Field(
        description=(
            "What to look up: Baoulé words as written or heard, or the meaning in French or English."
        )
    )
    limit: int = Field(default=3, ge=1, le=10, description="How many phrases to return at most.")


class LanguagesInput(BaseModel):
    """No arguments."""


def _explain(e: Exception) -> str:
    """A short message a model can act on (never holds a key: the exceptions never do)."""
    if isinstance(e, IvoireRateLimitError):
        wait = f" Retry in about {e.retry_after:.0f} s." if e.retry_after else " Retry shortly."
        return "The Ivorian-language service is rate limited." + wait
    return f"The call failed ({type(e).__name__}): {str(e)[:300]}"


class _IvoireTool(BaseTool):
    """Shared fields: language, backend (or remote API options)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    lang: str = "bci"
    backend: Any = Field(default=None, exclude=True)
    """An :class:`IvoireBackend`, ``"remote"``, ``"openrouter"``, ``"fake"`` or ``None`` (remote)."""
    base_url: str | None = None
    handle_errors: bool = False
    """Return a failed call to the model as a tool message instead of raising."""
    _backend: IvoireBackend | None = PrivateAttr(default=None)

    def model_post_init(self, __context: Any) -> None:
        self.lang = resolve_language(self.lang).code
        if self.handle_errors and not self.handle_tool_error:
            self.handle_tool_error = True

    def _get_backend(self) -> IvoireBackend:
        if self._backend is None:
            self._backend = make_backend(self.backend, None, self.base_url)
        return self._backend

    @contextmanager
    def _guard(self) -> Iterator[None]:
        """With ``handle_errors``: turn a failure into a ``ToolException`` the model can read."""
        try:
            yield
        except ToolException:
            raise
        except (IvoireError, ValueError, NotImplementedError) as e:
            if not self.handle_errors:
                raise
            raise ToolException(_explain(e)) from e


class IvoireTranslateTool(_IvoireTool):
    """Translate between an Ivorian language (Baoulé) and French or English."""

    name: str = "ivoire_translate"
    description: str = (
        "Translate text between Baoulé ('bci'), French ('fra') and English ('eng'). "
        "Input: the text, its language and the target language. Returns the translation only. "
        "Use it whenever you must read or write Baoulé: do not translate Baoulé yourself. "
        "Short, plain sentences translate best."
    )
    args_schema: ArgsSchema | None = TranslateInput
    style: str = "everyday"
    """The register used when the model names none."""
    model: str | None = None
    """The translator to use (``"mini"`` = the remote API's fast one); see :class:`IvoireTranslator`."""

    def _translator(self) -> IvoireTranslator:
        return IvoireTranslator(
            self.lang, style=self.style, backend=self._get_backend(), model=self.model
        )

    @staticmethod
    def _request(
        text: str, source_lang: str, target_lang: str, style: str | None
    ) -> dict[str, Any]:
        req: dict[str, Any] = {
            "text": text,
            "source": resolve_text_language(source_lang),
            "target": resolve_text_language(target_lang),
        }
        if style:
            req["style"] = style.strip().lower()
        return req

    def _run(
        self,
        text: str,
        source_lang: str = "bci",
        target_lang: str = "fra",
        style: str | None = None,
        run_manager: CallbackManagerForToolRun | None = None,
    ) -> str:
        with self._guard():
            req = self._request(text, source_lang, target_lang, style)
            return self._translator().invoke(req).text

    async def _arun(
        self,
        text: str,
        source_lang: str = "bci",
        target_lang: str = "fra",
        style: str | None = None,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
    ) -> str:
        with self._guard():
            req = self._request(text, source_lang, target_lang, style)
            return (await self._translator().ainvoke(req)).text


class IvoireTranscribeTool(_IvoireTool):
    """Transcribe a recording of Ivorian-language speech.

    The audio comes from, in order: ``audio_base64``, an ``audio`` content block, an ``audio_url``
    (http/https only; private and local addresses are refused unless ``allow_private_urls``), or,
    when the tool runs inside a LangGraph agent, the latest audio block in the conversation state.
    Local file paths are deliberately not accepted, so a model cannot make the tool read files.
    """

    name: str = "ivoire_transcribe"
    description: str = (
        "Transcribe a Baoulé voice recording into Baoulé text. Give audio_url (a public http/https "
        "link) or audio_base64. With no arguments, the latest recording the user sent in this "
        "conversation is used. The result is Baoulé: translate it with ivoire_translate if you "
        "need French or English."
    )
    args_schema: ArgsSchema | None = TranscribeInput
    allow_private_urls: bool = False
    """Allow URLs on loopback/private networks (for trusted, local deployments only)."""
    max_audio_bytes: int = MAX_AUDIO_BYTES

    def _local_audio(
        self, audio_base64: str | None, audio: dict[str, Any] | None, runtime: Any
    ) -> tuple[bytes | None, str | None]:
        """Audio that needs no download, or a URL still to fetch."""
        if audio_base64:
            return decode_base64_audio(audio_base64, max_bytes=self.max_audio_bytes), None
        block = audio
        if block is None and runtime is not None:
            state = getattr(runtime, "state", None)
            messages = (
                state.get("messages")
                if isinstance(state, dict)
                else getattr(state, "messages", None)
            )
            block = latest_audio_block(messages or [])
        if block is None:
            raise ValueError(
                "no audio: pass audio_url, audio_base64 or an audio block "
                "(or send a voice message in the conversation)"
            )
        if not is_audio_block(block):
            raise ValueError("'audio' must be an audio content block")
        url = block.get("url")
        if url and not str(url).startswith("data:") and not block.get("base64"):
            return None, str(url)
        return from_audio_block(block, max_bytes=self.max_audio_bytes), None

    def _run(
        self,
        audio_url: str | None = None,
        audio_base64: str | None = None,
        audio: dict[str, Any] | None = None,
        runtime: Any = None,
        run_manager: CallbackManagerForToolRun | None = None,
    ) -> str:
        with self._guard():
            data, url = (
                (None, audio_url) if audio_url else self._local_audio(audio_base64, audio, runtime)
            )
            if data is None:
                assert url is not None
                data = fetch_audio_url(
                    url, allow_private=self.allow_private_urls, max_bytes=self.max_audio_bytes
                )
            return IvoireTranscriber(self.lang, backend=self._get_backend()).invoke(data).text

    async def _arun(
        self,
        audio_url: str | None = None,
        audio_base64: str | None = None,
        audio: dict[str, Any] | None = None,
        runtime: Any = None,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
    ) -> str:
        with self._guard():
            data, url = (
                (None, audio_url) if audio_url else self._local_audio(audio_base64, audio, runtime)
            )
            if data is None:
                assert url is not None
                data = await afetch_audio_url(
                    url, allow_private=self.allow_private_urls, max_bytes=self.max_audio_bytes
                )
            t = await IvoireTranscriber(self.lang, backend=self._get_backend()).ainvoke(data)
            return t.text


class IvoireSpeakTool(_IvoireTool):
    """Speak a text aloud; the audio is the tool message's artifact.

    The artifact is a standard LangChain audio content block
    (``{"type": "audio", "base64": ..., "mime_type": "audio/wav", "extras": {...}}``), so it is
    JSON-serialisable and survives a checkpointer. Read the bytes with
    :func:`langchain_ivoire.audio.from_audio_block`.
    """

    name: str = "ivoire_speak"
    description: str = (
        "Speak a Baoulé text aloud (text-to-speech). Use it when the user should hear the answer. "
        "Input must already be in Baoulé: translate French or English with ivoire_translate first."
    )
    args_schema: ArgsSchema | None = SpeakInput
    response_format: str = "content_and_artifact"  # type: ignore[assignment]
    voice: str | None = None
    """``None`` = the default voice (Kouassi); ``"kouassi"`` (Kouassi) or ``"konan"`` (Konan); the
    deprecated alias ``"akissi"`` and the older ids ``"female"`` and ``"male"`` also work. Set by the developer,
    not chosen by the model."""
    audio_format: str | None = None
    """``None`` = WAV; ``"mp3"``, ``"opus"`` or ``"flac"`` where the backend can encode them."""

    def _speaker(self) -> IvoireSpeaker:
        return IvoireSpeaker(
            self.lang,
            backend=self._get_backend(),
            voice=self.voice,
            response_format=self.audio_format,
        )

    def _run(
        self, text: str, run_manager: CallbackManagerForToolRun | None = None
    ) -> tuple[str, AudioContentBlock]:
        with self._guard():
            s = self._speaker().invoke(text)
            return f"Spoke {s.audio_s or 0:.1f} s of audio.", to_audio_block(s)

    async def _arun(
        self, text: str, run_manager: AsyncCallbackManagerForToolRun | None = None
    ) -> tuple[str, AudioContentBlock]:
        with self._guard():
            s = await self._speaker().ainvoke(text)
            return f"Spoke {s.audio_s or 0:.1f} s of audio.", to_audio_block(s)


class IvoirePhrasebookTool(_IvoireTool):
    """Look up phrases a person has checked, instead of trusting machine translation.

    Example:
        .. code-block:: python

            from langchain_ivoire import IvoirePhrasebookTool

            tool = IvoirePhrasebookTool(phrasebook="phrasebook.json")
            tool.invoke({"query": "come and eat"})
            # '[{"bci": "Bla di like.", "fra": "Venez manger.", "eng": "Come and eat.", "score": 0.95}]'

    Args:
        phrasebook: a :class:`~langchain_ivoire.Phrasebook`, a JSON file path, or a list of
            entries (``{"bci": ..., "fra": ..., "eng": ...}``).
        min_score: similarity (0..1) a phrase needs to be returned.
    """

    name: str = "ivoire_phrasebook"
    description: str = (
        "Look up a checked Baoulé phrase (greetings, everyday sentences). Give Baoulé words as "
        "written or heard, or the meaning in French or English. Returns the closest checked "
        "phrases with their French and English meaning. Prefer a phrase found here over a "
        "machine translation; if nothing matches, use ivoire_translate."
    )
    args_schema: ArgsSchema | None = PhrasebookInput
    phrasebook: Any = Field(default=None, exclude=True)
    min_score: float = 0.6
    _book: Phrasebook | None = PrivateAttr(default=None)

    def model_post_init(self, __context: Any) -> None:
        super().model_post_init(__context)
        if self.phrasebook is None:
            raise ValueError("IvoirePhrasebookTool needs a phrasebook")
        self._book = Phrasebook.coerce(self.phrasebook, self.lang)

    def _run(
        self, query: str, limit: int = 3, run_manager: CallbackManagerForToolRun | None = None
    ) -> str:
        assert self._book is not None
        found = self._book.search(query, limit=limit, min_score=self.min_score)
        if not found:
            return "No checked phrase matches. Use ivoire_translate instead."
        rows = [
            {self.lang: m.phrase.text, **m.phrase.translations, "score": m.score} for m in found
        ]
        return json.dumps(rows, ensure_ascii=False)


class IvoireLanguagesTool(_IvoireTool):
    """Tell the model what the service supports (languages, directions, registers)."""

    name: str = "ivoire_languages"
    description: str = (
        "List what the Ivorian-language service supports: language codes, whether speech "
        "recognition and speech synthesis are available, translation directions and registers. "
        "Call it once if you are unsure whether a language or register is supported."
    )
    args_schema: ArgsSchema | None = LanguagesInput

    @staticmethod
    def _info(languages: list[dict[str, Any]]) -> str:
        return json.dumps({"languages": languages, "styles": list(STYLES)}, ensure_ascii=False)

    def _run(self, run_manager: CallbackManagerForToolRun | None = None) -> str:
        with self._guard():
            return self._info(self._get_backend().languages())

    async def _arun(self, run_manager: AsyncCallbackManagerForToolRun | None = None) -> str:
        with self._guard():
            return self._info(await self._get_backend().alanguages())


class IvoireToolkit(BaseToolkit):
    """The tools an agent needs to work in an Ivorian language, sharing one backend.

    Example:
        .. code-block:: python

            from langchain.agents import create_agent
            from langchain_ivoire import IvoireToolkit

            toolkit = IvoireToolkit(lang="bci", phrasebook="phrasebook.json")
            agent = create_agent("provider:model", tools=toolkit.get_tools())

    ``get_tools()`` returns ``ivoire_translate``, then ``ivoire_phrasebook`` (when a phrasebook is
    given), ``ivoire_transcribe`` and ``ivoire_speak`` (unless ``include_speech=False``) and
    ``ivoire_languages`` (when ``include_languages=True``).

    Args:
        lang: the Ivorian language (``"bci"``).
        backend: an :class:`~langchain_ivoire.IvoireBackend`, ``"remote"`` (default),
            ``"openrouter"`` or ``"fake"``. One instance is shared by every tool.
        api_key: remote backend options (default: ``IVOIRE_API_KEY`` / ``IVOIRE_BASE_URL``).
        base_url: See ``api_key``.
        style: the register the translate tool uses when the model names none.
        translate_model: the translator (``"mini"`` = the fast one); see
            :class:`~langchain_ivoire.IvoireTranslator`.
        voice: the voice of the speak tool (``"kouassi"`` or ``"konan"``).
        audio_format: the speak tool's audio format (``None`` = WAV).
        phrasebook: checked phrases for the phrasebook tool (a file path, a list or a
            :class:`~langchain_ivoire.Phrasebook`).
        include_speech: include the transcribe and speak tools.
        include_languages: include the ``ivoire_languages`` tool.
        handle_errors: give failures to the model as tool messages instead of raising (default).
        allow_private_urls: let the transcribe tool fetch private-network URLs (trusted setups).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    lang: str = "bci"
    backend: Any = Field(default=None, exclude=True)
    api_key: str | None = Field(default=None, exclude=True, repr=False)
    base_url: str | None = None
    style: str = "everyday"
    translate_model: str | None = None
    voice: str | None = None
    audio_format: str | None = None
    phrasebook: Any = Field(default=None, exclude=True)
    include_speech: bool = True
    include_languages: bool = False
    handle_errors: bool = True
    allow_private_urls: bool = False
    _backend: IvoireBackend | None = PrivateAttr(default=None)

    def model_post_init(self, __context: Any) -> None:
        self.lang = resolve_language(self.lang).code

    def get_backend(self) -> IvoireBackend:
        """The backend the tools share (built on first use)."""
        if self._backend is None:
            self._backend = make_backend(self.backend, self.api_key, self.base_url)
        return self._backend

    def get_tools(self) -> list[BaseTool]:
        common: dict[str, Any] = {
            "lang": self.lang,
            "backend": self.get_backend(),
            "handle_errors": self.handle_errors,
        }
        tools: list[BaseTool] = [
            IvoireTranslateTool(style=self.style, model=self.translate_model, **common)
        ]
        if self.phrasebook is not None:
            tools.append(IvoirePhrasebookTool(phrasebook=self.phrasebook, **common))
        if self.include_speech:
            tools += [
                IvoireTranscribeTool(allow_private_urls=self.allow_private_urls, **common),
                IvoireSpeakTool(voice=self.voice, audio_format=self.audio_format, **common),
            ]
        if self.include_languages:
            tools.append(IvoireLanguagesTool(**common))
        return tools


def get_tools(
    lang: str = "bci",
    backend: Any = None,
    *,
    include_speech: bool = True,
    phrasebook: PhrasebookLike | None = None,
    handle_errors: bool = False,
) -> list[BaseTool]:
    """All tools for ``lang`` sharing one backend.

    The short form of :class:`IvoireToolkit`; unlike the toolkit, failures raise unless
    ``handle_errors=True``.
    """
    return IvoireToolkit(
        lang=lang,
        backend=make_backend(backend, None, None),
        include_speech=include_speech,
        phrasebook=phrasebook,
        handle_errors=handle_errors,
    ).get_tools()
