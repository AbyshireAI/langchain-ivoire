"""LangChain integration for Ivorian languages: speech recognition, translation, speech synthesis,
a language wrapper for any chat model, agent tools and middleware, a cross-language retriever and a
prebuilt voice agent. Baoulé (``"bci"``) is implemented; Agni, Dioula and Bété are planned.
"""

from langchain_ivoire._languages import (
    LANGUAGES,
    SUPPORTED_LANGUAGES,
    Language,
    resolve_language,
)
from langchain_ivoire._version import __version__
from langchain_ivoire.agent import create_ivoire_agent
from langchain_ivoire.backends import (
    CachedBackend,
    FakeBackend,
    IvoireBackend,
    OpenRouterBackend,
    RemoteBackend,
    get_backend,
)
from langchain_ivoire.chat import IvoireLanguageChat, with_language
from langchain_ivoire.document_loaders import IvoireAudioLoader
from langchain_ivoire.embeddings import IvoireEmbeddings
from langchain_ivoire.exceptions import (
    IvoireAPIError,
    IvoireApprovalRequiredError,
    IvoireAuthenticationError,
    IvoireConfigError,
    IvoireConnectionError,
    IvoireDependencyError,
    IvoireError,
    IvoireIdempotencyConflictError,
    IvoireInvalidRequestError,
    IvoireNotFoundError,
    IvoirePermissionError,
    IvoireRateLimitError,
    IvoireServerError,
    IvoireTooLargeError,
    IvoireUnsupportedError,
    IvoireUnsupportedLanguageError,
    IvoireUpstreamUnavailableError,
)
from langchain_ivoire.graph import VoiceAgentState, create_voice_agent
from langchain_ivoire.middleware import IvoireLanguageMiddleware
from langchain_ivoire.phrasebook import Phrase, Phrasebook, PhraseMatch, sound_skeleton
from langchain_ivoire.retrievers import IvoireTranslatingRetriever
from langchain_ivoire.speaker import IvoireSpeaker
from langchain_ivoire.tools import (
    IvoireLanguagesTool,
    IvoirePhrasebookTool,
    IvoireSpeakTool,
    IvoireToolkit,
    IvoireTranscribeTool,
    IvoireTranslateTool,
    get_tools,
)
from langchain_ivoire.transcriber import IvoireTranscriber
from langchain_ivoire.translator import IvoireTranslator
from langchain_ivoire.types import RateLimit, Speech, SpeechChunk, Transcription, Translation

__all__ = [
    "LANGUAGES",
    "SUPPORTED_LANGUAGES",
    "CachedBackend",
    "FakeBackend",
    "IvoireAPIError",
    "IvoireApprovalRequiredError",
    "IvoireAudioLoader",
    "IvoireAuthenticationError",
    "IvoireBackend",
    "IvoireConfigError",
    "IvoireConnectionError",
    "IvoireDependencyError",
    "IvoireEmbeddings",
    "IvoireError",
    "IvoireIdempotencyConflictError",
    "IvoireInvalidRequestError",
    "IvoireLanguageChat",
    "IvoireLanguageMiddleware",
    "IvoireLanguagesTool",
    "IvoireNotFoundError",
    "IvoirePermissionError",
    "IvoirePhrasebookTool",
    "IvoireRateLimitError",
    "IvoireServerError",
    "IvoireSpeakTool",
    "IvoireSpeaker",
    "IvoireTooLargeError",
    "IvoireToolkit",
    "IvoireTranscribeTool",
    "IvoireTranscriber",
    "IvoireTranslateTool",
    "IvoireTranslatingRetriever",
    "IvoireTranslator",
    "IvoireUnsupportedError",
    "IvoireUnsupportedLanguageError",
    "IvoireUpstreamUnavailableError",
    "Language",
    "OpenRouterBackend",
    "Phrase",
    "PhraseMatch",
    "Phrasebook",
    "RateLimit",
    "RemoteBackend",
    "Speech",
    "SpeechChunk",
    "Transcription",
    "Translation",
    "VoiceAgentState",
    "__version__",
    "create_ivoire_agent",
    "create_voice_agent",
    "get_backend",
    "get_tools",
    "resolve_language",
    "sound_skeleton",
    "with_language",
]
