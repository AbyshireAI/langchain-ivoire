"""HTTP client for the Abyshire Baoulé API (``https://api.abyshire.ci``) or a self-hosted server.

Endpoints used:

=========================  ===================================================================
``POST /v1/translate``     ``{"texts", "source", "target", "style"}`` ->
                           ``{"texts", "pivot", "model", "timings_ms", "usage", "request_id"}``
``GET  /v1/languages``     languages and what each supports (ASR, TTS, MT directions, styles)
``GET  /v1/models``        model names and versions
``GET  /health``           status
``POST /listen_bci``       multipart ``audio`` -> ``{bci, fra, eng, asr_confidence, ...}``
``POST /tts_bci?b64=1``    ``{"bci": text}`` -> ``{audio_b64}`` (the WAV inline). A server that
                           answers with ``audio_url`` instead has the WAV fetched from
                           ``base_url + audio_url``
``POST /v1/audio/speech``  ``{"model", "input", "voice", "response_format"}`` -> audio bytes; used
                           for MP3, Opus and FLAC, and for streamed PCM
``POST /speak_bci``        ``{"text": English, "use_phrasebook": bool}`` -> ``{fra, bci, audio_url}``
``POST /listen_eng``       multipart ``audio`` -> English ASR (self-hosted servers only)
``POST /agent_text``       ``{"fra": ...}`` or ``{"eng": ...}`` -> server-side LLM reply (self-hosted
                           servers only)
=========================  ===================================================================

``base_url`` may or may not end in ``/v1``: the ``/v1/...`` endpoints are found either way, and the
older endpoints are served under both prefixes.

* **Authentication:** ``Authorization: Bearer <key>``. The key comes from ``api_key=`` or
  ``IVOIRE_API_KEY`` and is never logged, printed or included in exceptions. A LAN server needs none.
* **Errors:** RFC 9457 ``application/problem+json`` answers become typed exceptions
  (see :mod:`langchain_ivoire.exceptions`) carrying the problem ``code`` and the ``X-Request-Id``.
* **Retries:** 429, 502, 503 and 504 answers and connection failures are retried with exponential
  backoff and jitter; ``Retry-After`` (seconds or an HTTP date) is honoured, capped at
  ``max_backoff``. Every POST carries an ``Idempotency-Key`` that stays the same across the retries
  of one call, so a retried request is never applied twice.
* **Batching:** :meth:`RemoteBackend.translate` sends at most 32 texts per request and splits texts
  longer than 1000 characters at sentence boundaries, then joins the pieces again.
* **Quota and usage:** :attr:`RemoteBackend.rate_limit` holds the latest ``X-RateLimit-*`` values
  and :attr:`RemoteBackend.usage` totals the ``usage`` the API reported (characters, tokens, audio
  seconds, requests).
* **Logging:** the ``langchain_ivoire`` logger writes one DEBUG line per attempt (method, path,
  status, duration, request id). Headers and bodies are never logged.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import email.utils
import logging
import os
import random
import re
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlsplit

import httpx

from langchain_ivoire._audio import sniff_media_type, wav_info
from langchain_ivoire._settings import SettingsLike, load_settings, section
from langchain_ivoire._version import __version__
from langchain_ivoire.backends.base import IvoireBackend, pivot_path
from langchain_ivoire.exceptions import (
    IvoireAPIError,
    IvoireAuthenticationError,
    IvoireConfigError,
    IvoireConnectionError,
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
from langchain_ivoire.types import RateLimit, Speech, SpeechChunk, Transcription, Translation

__all__ = [
    "DEFAULT_BASE_URL",
    "FAST_TRANSLATE_MODEL",
    "MAX_BATCH",
    "MAX_TEXT_CHARS",
    "SPEECH_FORMATS",
    "RemoteBackend",
    "resolve_translate_model",
]

logger = logging.getLogger("langchain_ivoire")

DEFAULT_BASE_URL = "https://api.abyshire.ci"
FAST_TRANSLATE_MODEL = "abyshire/translate-baoule-mini"
"""The fast translator: Baoulé and French only, lower latency and cost."""
SPEAK_MODEL = "abyshire/speak-baoule"
SPEECH_FORMATS: dict[str, str] = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "opus": "audio/ogg",
    "flac": "audio/flac",
}
"""Speech encodings the API offers, with the media type of each."""
PCM_SAMPLE_RATE = 24000
"""Sample rate of streamed PCM when the server names none."""

_MODEL_ALIASES: dict[str, str | None] = {
    "default": None,
    "standard": None,
    "mini": FAST_TRANSLATE_MODEL,
    "fast": FAST_TRANSLATE_MODEL,
}
_FAST_MODELS = frozenset({FAST_TRANSLATE_MODEL, "translate-baoule-mini"})
_PUBLIC_PATHS = ("/health", "/models")


def resolve_translate_model(model: str | None) -> str | None:
    """A translator name -> the model id to send (``None`` = the server's default translator).

    ``"mini"`` and ``"fast"`` name the fast translator; ``"default"`` and ``"standard"`` the
    default one; any other string is sent as given.
    """
    if model is None:
        return None
    if not isinstance(model, str) or not model.strip():
        raise IvoireConfigError("the translator model must be a non-empty string or None")
    m = model.strip()
    return _MODEL_ALIASES.get(m.lower(), m)


def _header_int(resp: httpx.Response, name: str) -> int | None:
    v = (resp.headers.get(name) or "").strip()
    return int(v) if v.isdigit() else None


def _rate_limit(resp: httpx.Response) -> RateLimit | None:
    limit = _header_int(resp, "x-ratelimit-limit")
    remaining = _header_int(resp, "x-ratelimit-remaining")
    if limit is None and remaining is None:
        return None
    return RateLimit(limit=limit, remaining=remaining)


MAX_BATCH = 32
"""Most texts the server accepts in one ``/v1/translate`` request."""
MAX_TEXT_CHARS = 1000
"""Longest text the server accepts; longer texts are split at sentence boundaries."""

_RETRY_STATUS = frozenset({429, 502, 503, 504})

_BY_CODE: dict[str, type[IvoireAPIError]] = {
    "invalid_request": IvoireInvalidRequestError,
    "too_large": IvoireTooLargeError,
    "unsupported_language": IvoireUnsupportedLanguageError,
    "unauthorized": IvoireAuthenticationError,
    "forbidden": IvoirePermissionError,
    "not_found": IvoireNotFoundError,
    "model_not_found": IvoireNotFoundError,
    "method_not_allowed": IvoireNotFoundError,
    "length_required": IvoireInvalidRequestError,
    "idempotency_conflict": IvoireIdempotencyConflictError,
    "rate_limited": IvoireRateLimitError,
    "upstream_unavailable": IvoireUpstreamUnavailableError,
    "internal": IvoireServerError,
}


def _by_status(code: int) -> type[IvoireAPIError]:
    if code in (400, 411, 422):
        return IvoireInvalidRequestError
    if code == 413:
        return IvoireTooLargeError
    if code == 401:
        return IvoireAuthenticationError
    if code == 403:
        return IvoirePermissionError
    if code in (404, 405):
        return IvoireNotFoundError
    if code == 409:
        return IvoireIdempotencyConflictError
    if code == 429:
        return IvoireRateLimitError
    if code == 503:
        return IvoireUpstreamUnavailableError
    if code >= 500:
        return IvoireServerError
    return IvoireAPIError


def _json_body(resp: httpx.Response) -> Any:
    try:
        return resp.json()
    except ValueError:
        return None


def _problem(resp: httpx.Response) -> dict[str, Any] | None:
    """The RFC 9457 problem details of an error answer, if it has them."""
    body = _json_body(resp)
    if not isinstance(body, dict):
        return None
    ctype = resp.headers.get("content-type", "")
    if ctype.startswith("application/problem+json") or ("code" in body and "title" in body):
        return {k: body[k] for k in ("type", "title", "status", "detail", "code") if k in body}
    return None


def _error_message(resp: httpx.Response) -> str:
    body = _json_body(resp)
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):  # OpenAI-style {"error": {"message": ..., "code": ...}}
            err = err.get("message")
        msg = body.get("detail") or body.get("title") or err or body.get("message")
        if msg:
            return str(msg)[:300]
    return (resp.text or resp.reason_phrase or "error")[:300]


def _request_id(resp: httpx.Response) -> str | None:
    rid = resp.headers.get("x-request-id")
    if rid:
        return str(rid)
    body = _json_body(resp)
    if isinstance(body, dict) and isinstance(body.get("request_id"), str):
        return str(body["request_id"])
    return None


def _retry_after(resp: httpx.Response) -> float | None:
    """``Retry-After`` in seconds (delta-seconds or an HTTP date)."""
    v = (resp.headers.get("retry-after") or "").strip()
    if not v:
        return None
    if v.replace(".", "", 1).isdigit():
        return float(v)
    try:
        when = email.utils.parsedate_to_datetime(v)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())


_KEY_HINT = "set IVOIRE_API_KEY or pass api_key=; keys are issued by Abyshire"


def _raise_for_status(resp: httpx.Response, key_hint: str = _KEY_HINT) -> None:
    status = resp.status_code
    if status < 400:
        return
    problem = _problem(resp)
    code = (problem or {}).get("code")
    cls = _BY_CODE.get(str(code)) if code else None
    cls = cls or _by_status(status)
    rid = _request_id(resp)
    msg = f"{status}{f' {code}' if code else ''} from {resp.request.method} {resp.request.url.path}"
    msg += f": {_error_message(resp)}"
    if rid:
        msg += f" (request id {rid})"
    if cls is IvoireAuthenticationError:
        msg += f" ({key_hint})"
    kw: dict[str, Any] = {"code": code, "problem": problem, "request_id": rid}
    if issubclass(cls, IvoireRateLimitError):
        err = cls(msg, status, _retry_after(resp), **kw)
        quota = _rate_limit(resp)
        if quota is not None:
            err.limit, err.remaining = quota.limit, quota.remaining
        raise err
    raise cls(msg, status, **kw)


def _split_long(text: str, limit: int = MAX_TEXT_CHARS) -> list[str]:
    """Split ``text`` into pieces of at most ``limit`` characters, at sentence ends if possible."""
    if len(text) <= limit:
        return [text]
    pieces: list[str] = []
    cur = ""
    for sent in re.split(r"(?<=[.!?…])\s+", text.strip()):
        words = sent.split() if len(sent) > limit else [sent]
        for w in words:
            while len(w) > limit:  # one very long token
                if cur:
                    pieces.append(cur)
                    cur = ""
                pieces.append(w[:limit])
                w = w[limit:]
            if not cur:
                cur = w
            elif len(cur) + 1 + len(w) <= limit:
                cur = f"{cur} {w}"
            else:
                pieces.append(cur)
                cur = w
    if cur:
        pieces.append(cur)
    return pieces


class _TranslatePlan:
    """Texts -> request batches, and the answers back -> :class:`Translation` objects."""

    def __init__(
        self,
        texts: list[str],
        source: str,
        target: str,
        style: str,
        wire_style: str | None = None,
        model: str | None = None,
    ) -> None:
        self.texts, self.source, self.target, self.style = texts, source, target, style
        self.wire_style = wire_style or style
        """The style name sent to the server (see ``RemoteBackend.style_aliases``)."""
        self.model = model
        """The translator to ask for (``None``: the server's default; the field is then not sent)."""
        self.owner: list[int] = []
        self.pieces: list[str] = []
        for i, t in enumerate(texts):
            for p in _split_long(t):
                self.pieces.append(p)
                self.owner.append(i)
        self.batches = [
            self.pieces[i : i + MAX_BATCH] for i in range(0, len(self.pieces), MAX_BATCH)
        ]
        self.outs: list[str] = []
        self.pivots: list[str | None] = []
        self.timings: dict[str, int] = {}
        self.request_ids: list[str] = []
        self.models: dict[str, Any] = {}
        self.usage: dict[str, int] = {}

    def payload(self, batch: list[str]) -> dict[str, Any]:
        body: dict[str, Any] = {
            "texts": batch,
            "source": self.source,
            "target": self.target,
            "style": self.wire_style,
        }
        if self.model:
            body["model"] = self.model
        return body

    def add(self, batch: list[str], d: dict[str, Any], rid: str | None) -> None:
        outs = [str(x) for x in d.get("texts") or []]
        if len(outs) != len(batch):
            raise IvoireServerError(
                f"/v1/translate returned {len(outs)} texts for {len(batch)}", 200, request_id=rid
            )
        self.outs += outs
        pivot = (d.get("pivot") or {}).get("fra")
        self.pivots += [str(p) for p in pivot] if pivot else [None] * len(batch)
        for k, v in (d.get("timings_ms") or {}).items():
            if isinstance(v, (int, float)):
                self.timings[k] = self.timings.get(k, 0) + int(v)
        for k, v in (d.get("usage") or {}).items():
            if isinstance(v, (int, float)):
                self.usage[k] = self.usage.get(k, 0) + int(v)
        if d.get("model"):
            self.models = dict(d["model"])
        rid = rid or d.get("request_id")
        if rid:
            self.request_ids.append(str(rid))

    def results(self) -> list[Translation]:
        n = len(self.texts)
        outs: list[list[str]] = [[] for _ in range(n)]
        pivs: list[list[str]] = [[] for _ in range(n)]
        has_pivot = [False] * n
        for i, o, p in zip(self.owner, self.outs, self.pivots, strict=True):
            outs[i].append(o)
            if p is not None:
                pivs[i].append(p)
                has_pivot[i] = True
        meta: dict[str, Any] = {"model": self.models, "usage": self.usage}
        if self.request_ids:
            meta["request_id"] = self.request_ids[-1]
            if len(self.request_ids) > 1:
                meta["request_ids"] = list(self.request_ids)
        res = []
        for i, src in enumerate(self.texts):
            text = " ".join(outs[i])
            via: tuple[tuple[str, str], ...] = ((self.target, text),)
            if has_pivot[i] and "fra" not in (self.source, self.target):
                via = (("fra", " ".join(pivs[i])), *via)
            res.append(
                Translation(
                    text=text,
                    source=self.source,
                    target=self.target,
                    source_text=src,
                    style=self.style,
                    via=via,
                    timings_ms=dict(self.timings),
                    metadata=dict(meta),
                )
            )
        return res


def _endpoint_missing(e: IvoireAPIError) -> bool:
    """A 404/405 without problem details: the server predates this endpoint."""
    return e.status_code in (404, 405) and e.code is None


class RemoteBackend(IvoireBackend):
    """Calls the hosted Abyshire API (default) or a self-hosted server.

    Args:
        api_key: API key; defaults to the ``IVOIRE_API_KEY`` environment variable. Not needed on a LAN.
        base_url: defaults to ``IVOIRE_BASE_URL`` or ``https://api.abyshire.ci``.
            Any server that speaks this API works: the hosted API's gateway (the default), another
            Abyshire gateway URL you were given, or a self-hosted server (``http://<host>:8090``).
        timeout: seconds per request, or an ``httpx.Timeout`` (e.g.
            ``httpx.Timeout(60, connect=5)`` to give up quickly when the API cannot be reached).
        max_retries: retries for 429/502/503/504 answers and connection errors.
        backoff_factor: first retry delay in seconds (doubles each retry, plus jitter).
        max_backoff: cap on one delay (also caps ``Retry-After``).
        use_phrasebook: let the server answer English->Baoulé from its checked phrasebook
            (only used by the fallback for servers without ``/v1/translate``).
        client: bring your own ``httpx`` clients (proxies, mTLS, testing).
        async_client: See ``client``.
        style_aliases: style -> name sent to the server, for a server that names a style
            differently (default: the ``"remote"`` section of the settings file, else none).
        settings: settings file path, or the settings as a mapping (default: looked up; see
            :mod:`langchain_ivoire._settings`).
        translate_model: the translator ``/v1/translate`` should use: ``None`` (the default
            translator), ``"mini"`` (the fast one: Baoulé and French only, lower latency and
            cost) or a model id. English directions always use the default translator, because
            the fast one does not serve them.
        transcribe_translations: let the server also translate each transcript to French and
            English (kept in ``Transcription.metadata["translations"]``). ``False`` skips those
            two model passes, which makes speech recognition faster; use it when you translate
            yourself (the voice agent and the middleware do).
        inline_audio: ask ``/tts_bci`` for the WAV inline (one request per clip instead of two).
            A server that does not know the option answers with ``audio_url``, which is then
            fetched as before.

    Attributes:
        rate_limit: the quota from the latest answer (:class:`~langchain_ivoire.types.RateLimit`),
            ``None`` until the API has reported one.
        usage: running totals of what the API reported for this backend: ``requests``,
            ``characters``, ``prompt_tokens``, ``completion_tokens``, ``total_tokens``,
            ``audio_seconds`` and ``segments``. Reset with :meth:`reset_usage`.
        last_request_id: the ``X-Request-Id`` of the latest answer.
    """

    name = "remote"
    _key_hint = _KEY_HINT
    speak_model = SPEAK_MODEL

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        *,
        timeout: float | httpx.Timeout = 60.0,
        max_retries: int = 3,
        backoff_factor: float = 0.5,
        max_backoff: float = 20.0,
        use_phrasebook: bool = False,
        client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
        style_aliases: Mapping[str, str] | None = None,
        settings: SettingsLike = None,
        translate_model: str | None = None,
        transcribe_translations: bool = True,
        inline_audio: bool = True,
    ) -> None:
        self.base_url = (base_url or os.environ.get("IVOIRE_BASE_URL") or DEFAULT_BASE_URL).rstrip(
            "/"
        )
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")
        key = api_key if api_key is not None else os.environ.get("IVOIRE_API_KEY")
        self._api_key: str | None = (key or "").strip() or None
        self.timeout = timeout
        self.max_retries = max(0, int(max_retries))
        self.backoff_factor = backoff_factor
        self.max_backoff = max_backoff
        self.use_phrasebook = use_phrasebook
        self._client = client
        self._aclient = async_client
        self._own_client = client is None
        self._own_aclient = async_client is None
        self._hosted = (urlsplit(self.base_url).hostname or "").lower() == "api.abyshire.ci"
        self.translate_model = resolve_translate_model(translate_model)
        self.transcribe_translations = bool(transcribe_translations)
        self.inline_audio = bool(inline_audio)
        self.rate_limit: RateLimit | None = None
        self.usage: dict[str, float] = {}
        self._usage_lock = threading.Lock()
        self._aclient_loop: asyncio.AbstractEventLoop | None = None
        if style_aliases is None:
            style_aliases = section(load_settings(settings), "remote").get("style_aliases")
        if style_aliases is not None and not (
            isinstance(style_aliases, Mapping)
            and all(isinstance(k, str) and isinstance(v, str) for k, v in style_aliases.items())
        ):
            raise IvoireConfigError("style_aliases must map strings to strings")
        self.style_aliases: dict[str, str] = dict(style_aliases or {})
        self._has_translate: bool | None = None  # learned from the server (404 -> False)
        self.last_request_id: str | None = None
        """``X-Request-Id`` of the latest response (for support requests)."""

    def __repr__(self) -> str:  # never show the key
        return (
            f"RemoteBackend(base_url={self.base_url!r}, api_key={'***' if self._api_key else None})"
        )

    @property
    def has_api_key(self) -> bool:
        return self._api_key is not None

    # ---- HTTP plumbing -----------------------------------------------------------------------
    def _headers(self, idempotency_key: str | None = None) -> dict[str, str]:
        h = {"User-Agent": f"langchain-ivoire/{__version__}", "Accept": "application/json"}
        if self._api_key:
            h["Authorization"] = f"Bearer {self._api_key}"
        if idempotency_key:
            h["Idempotency-Key"] = idempotency_key
        return h

    def _url(self, path: str) -> str:
        return self.base_url + "/" + path.lstrip("/")

    def _v1(self, path: str) -> str:
        """Path of a ``/v1`` endpoint, whether or not ``base_url`` already ends in ``/v1``."""
        return path if self.base_url.endswith("/v1") else "/v1" + path

    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self.timeout, follow_redirects=False)
        return self._client

    @property
    def async_client(self) -> httpx.AsyncClient:
        """The async client; an owned one is rebuilt when used from a new event loop (an
        ``httpx.AsyncClient`` cannot outlive the loop it was first used in, e.g. across
        ``asyncio.run`` calls)."""
        try:
            loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        stale = self._own_aclient and loop is not None and self._aclient_loop is not loop
        if self._aclient is None or stale:
            self._aclient = httpx.AsyncClient(timeout=self.timeout, follow_redirects=False)
            self._own_aclient = True
            self._aclient_loop = loop
        return self._aclient

    def _delay(self, attempt: int, resp: httpx.Response | None) -> float:
        ra = _retry_after(resp) if resp is not None else None
        if ra is not None:
            return float(min(ra, self.max_backoff))
        base = self.backoff_factor * (2.0**attempt)
        return min(base + random.uniform(0, self.backoff_factor), self.max_backoff)

    def _note(self, resp: httpx.Response) -> None:
        """Remember what an answer says about the request id and the quota."""
        self.last_request_id = _request_id(resp) or self.last_request_id
        quota = _rate_limit(resp)
        if quota is not None:
            self.rate_limit = quota
        self._count({"requests": 1})

    def _finish(self, resp: httpx.Response) -> httpx.Response:
        self._note(resp)
        _raise_for_status(resp, self._key_hint)
        return resp

    def _count(self, usage: Any) -> None:
        """Add a ``usage`` object from the API to the running totals."""
        if not isinstance(usage, Mapping):
            return
        with self._usage_lock:
            for k, v in usage.items():
                key = "audio_seconds" if k == "seconds" else str(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    self.usage[key] = round(self.usage.get(key, 0) + v, 3)

    def reset_usage(self) -> dict[str, float]:
        """Clear :attr:`usage` and return the totals it held."""
        with self._usage_lock:
            old, self.usage = self.usage, {}
        return old

    def _require_key(self, path: str, own_client: bool) -> None:
        """Fail before any network I/O when the hosted API is called without a key.

        Only for the HTTP clients this backend builds itself: a caller-supplied client may add
        credentials of its own (a proxy, mTLS).
        """
        if self._api_key is not None or not self._hosted or not own_client:
            return
        if path.rstrip("/").endswith(_PUBLIC_PATHS):
            return
        raise IvoireAuthenticationError(
            f"no API key for {self.base_url}: {self._key_hint} (no request was sent). "
            "To work offline, use backend='fake'.",
            None,
            code="missing_api_key",
        )

    def _log(
        self, method: str, path: str, attempt: int, t0: float, resp: httpx.Response | None, err: str
    ) -> None:
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "%s %s -> %s in %d ms (attempt %d, request id %s)",
                method,
                path.split("?", 1)[0],
                resp.status_code if resp is not None else err,
                round((time.perf_counter() - t0) * 1000),
                attempt + 1,
                (_request_id(resp) if resp is not None else None) or "-",
            )

    def _unreachable(self, e: Exception) -> IvoireConnectionError:
        hint = "; the request timed out" if isinstance(e, httpx.TimeoutException) else ""
        return IvoireConnectionError(f"cannot reach {self.base_url} ({type(e).__name__}){hint}")

    def _request(
        self,
        method: str,
        path: str,
        *,
        headers_override: Callable[[str | None], dict[str, str]] | None = None,
        **kw: Any,
    ) -> httpx.Response:
        self._require_key(path, self._own_client)
        idem = str(uuid.uuid4()) if method == "POST" else None
        make_headers = headers_override or self._headers
        for attempt in range(self.max_retries + 1):
            resp: httpx.Response | None = None
            t0 = time.perf_counter()
            try:
                resp = self.client.request(
                    method, self._url(path), headers=make_headers(idem), **kw
                )
            except httpx.TransportError as e:
                self._log(method, path, attempt, t0, None, type(e).__name__)
                if attempt >= self.max_retries:
                    raise self._unreachable(e) from None
            else:
                self._log(method, path, attempt, t0, resp, "")
                if resp.status_code not in _RETRY_STATUS or attempt >= self.max_retries:
                    return self._finish(resp)
            time.sleep(self._delay(attempt, resp))
        raise AssertionError("unreachable")  # pragma: no cover

    async def _arequest(
        self,
        method: str,
        path: str,
        *,
        headers_override: Callable[[str | None], dict[str, str]] | None = None,
        **kw: Any,
    ) -> httpx.Response:
        self._require_key(path, self._own_aclient)
        idem = str(uuid.uuid4()) if method == "POST" else None
        make_headers = headers_override or self._headers
        for attempt in range(self.max_retries + 1):
            resp: httpx.Response | None = None
            t0 = time.perf_counter()
            try:
                resp = await self.async_client.request(
                    method, self._url(path), headers=make_headers(idem), **kw
                )
            except httpx.TransportError as e:
                self._log(method, path, attempt, t0, None, type(e).__name__)
                if attempt >= self.max_retries:
                    raise self._unreachable(e) from None
            else:
                self._log(method, path, attempt, t0, resp, "")
                if resp.status_code not in _RETRY_STATUS or attempt >= self.max_retries:
                    return self._finish(resp)
            await asyncio.sleep(self._delay(attempt, resp))
        raise AssertionError("unreachable")  # pragma: no cover

    @staticmethod
    def _check_lang(lang: str) -> None:
        if lang != "bci":
            raise IvoireUnsupportedError(f"the remote API only serves Baoulé ('bci'), not {lang!r}")

    # ---- service info ------------------------------------------------------------------------
    def health(self) -> dict[str, Any]:
        r: dict[str, Any] = self._request("GET", "/health").json()
        return r

    async def ahealth(self) -> dict[str, Any]:
        r: dict[str, Any] = (await self._arequest("GET", "/health")).json()
        return r

    def languages(self) -> list[dict[str, Any]]:
        """``GET /v1/languages``: each language with ``asr``, ``tts``, ``mt`` and ``styles``."""
        d = self._request("GET", self._v1("/languages")).json()
        return list(d.get("languages") or [])

    async def alanguages(self) -> list[dict[str, Any]]:
        d = (await self._arequest("GET", self._v1("/languages"))).json()
        return list(d.get("languages") or [])

    def models(self) -> dict[str, Any]:
        """``GET /v1/models``: the model names and versions the server runs."""
        r: dict[str, Any] = self._request("GET", self._v1("/models")).json()
        return r

    async def amodels(self) -> dict[str, Any]:
        r: dict[str, Any] = (await self._arequest("GET", self._v1("/models"))).json()
        return r

    # ---- speech ------------------------------------------------------------------------------
    @staticmethod
    def _files(audio: bytes) -> dict[str, tuple[str, bytes, str]]:
        fname, mime = sniff_media_type(audio)
        return {"audio": (fname, audio, mime)}

    @staticmethod
    def _transcription(d: dict[str, Any], audio: bytes, lang: str) -> Transcription:
        heard = d.get("heard_bci") or d.get("bci") or ""
        info = wav_info(audio)
        meta: dict[str, Any] = {
            "server_route": d.get("route"),
            "timings_ms": d.get("timings_ms"),
            "translations": {"fra": d.get("fra", ""), "eng": d.get("eng", "")},
        }
        if d.get("usage"):
            meta["usage"] = d["usage"]
        if d.get("request_id"):
            meta["request_id"] = str(d["request_id"])
        if d.get("phrase"):  # the server snapped the utterance to a phrasebook entry
            meta["server_phrase"] = d["phrase"]
            meta["server_text"] = d.get("bci", "")
        conf = d.get("asr_confidence")
        return Transcription(
            text=heard,
            lang=lang,
            confidence=float(conf) if conf is not None else None,
            segments=(heard,) if heard else (),
            audio_s=d.get("audio_s")
            if d.get("audio_s") is not None
            else (info[1] if info else None),
            low_confidence=bool(d.get("low_confidence")),
            metadata=meta,
        )

    def _listen_kw(self, audio: bytes) -> dict[str, Any]:
        kw: dict[str, Any] = {"files": self._files(audio)}
        if not self.transcribe_translations:
            kw["params"] = {"translate": "0"}
        return kw

    def transcribe(self, audio: bytes, *, lang: str) -> Transcription:
        self._check_lang(lang)
        d = self._request("POST", "/listen_bci", **self._listen_kw(audio)).json()
        self._count(d.get("usage"))
        return self._transcription(d, audio, lang)

    async def atranscribe(self, audio: bytes, *, lang: str) -> Transcription:
        self._check_lang(lang)
        d = (await self._arequest("POST", "/listen_bci", **self._listen_kw(audio))).json()
        self._count(d.get("usage"))
        return self._transcription(d, audio, lang)

    def _speech(self, d: dict[str, Any], wav: bytes, text: str, lang: str) -> Speech:
        info = wav_info(wav)
        self._count(d.get("usage"))
        keys = ("timings_ms", "phrase", "fra", "eng", "usage", "voice", "model", "request_id")
        return Speech(
            audio=wav,
            text=d.get("bci", text),
            lang=lang,
            sample_rate=info[0] if info else None,
            audio_s=info[1] if info else d.get("audio_s"),
            metadata={k: d[k] for k in keys if k in d},
        )

    def _tts_kw(self, text: str, voice: str | None) -> dict[str, Any]:
        kw: dict[str, Any] = {"json": _tts_body(text, voice)}
        if self.inline_audio:
            kw["params"] = {"b64": "1"}
        return kw

    @staticmethod
    def _inline_wav(d: dict[str, Any]) -> bytes | None:
        """The WAV a ``/tts_bci`` answer carries inline, if it does."""
        b64 = d.get("audio_b64")
        if not isinstance(b64, str) or not b64:
            return None
        try:
            return base64.b64decode(b64, validate=True)
        except (binascii.Error, ValueError):
            raise IvoireServerError(
                "/tts_bci returned audio that is not valid base64", 200
            ) from None

    @staticmethod
    def _speech_format(response_format: str | None) -> str:
        fmt = (response_format or "wav").strip().lower()
        if fmt not in SPEECH_FORMATS:
            raise ValueError(
                f"unknown response_format {response_format!r}; choose one of "
                f"{', '.join(SPEECH_FORMATS)} (or stream PCM with synthesize_stream)"
            )
        return fmt

    def _speech_body(self, text: str, voice: str | None, fmt: str) -> dict[str, Any]:
        """Body of ``POST /v1/audio/speech``; ``voice`` is sent only when chosen."""
        body: dict[str, Any] = {"model": self.speak_model, "input": text, "response_format": fmt}
        if voice is not None:
            body["voice"] = voice
        return body

    def _audio_headers(self, idempotency_key: str | None) -> dict[str, str]:
        return {**self._headers(idempotency_key), "Accept": "application/json, audio/*;q=0.9"}

    def _encoded(self, resp: httpx.Response, text: str, lang: str, fmt: str) -> Speech:
        """An ``/v1/audio/speech`` answer (MP3, Opus, FLAC or WAV bytes) as a :class:`Speech`."""
        ctype = resp.headers.get("content-type", "").split(";")[0].strip().lower()
        if not ctype.startswith("audio/"):
            raise IvoireServerError(
                "the speech request was not answered with audio",
                resp.status_code,
                request_id=_request_id(resp),
            )
        audio = resp.content
        info = wav_info(audio) if fmt == "wav" else None
        secs = resp.headers.get("x-usage-audio-seconds")
        chars = resp.headers.get("x-usage-characters")
        usage: dict[str, float] = {}
        try:
            if secs:
                usage["audio_seconds"] = float(secs)
            if chars:
                usage["characters"] = int(chars)
        except ValueError:
            usage = {}
        self._count(usage)
        meta: dict[str, Any] = {"model": self.speak_model, "format": fmt}
        if usage:
            meta["usage"] = usage
        rid = _request_id(resp)
        if rid:
            meta["request_id"] = rid
        return Speech(
            audio=audio,
            text=text,
            lang=lang,
            sample_rate=info[0] if info else None,
            audio_s=info[1] if info else usage.get("audio_seconds"),
            media_type=ctype,
            metadata=meta,
        )

    def synthesize(
        self,
        text: str,
        *,
        lang: str,
        voice: str | None = None,
        response_format: str | None = None,
    ) -> Speech:
        self._check_lang(lang)
        fmt = self._speech_format(response_format)
        if fmt != "wav":
            r = self._request(
                "POST",
                self._v1("/audio/speech"),
                json=self._speech_body(text, voice, fmt),
                headers_override=self._audio_headers,
            )
            return self._encoded(r, text, lang, fmt)
        d = self._request("POST", "/tts_bci", **self._tts_kw(text, voice)).json()
        wav = self._inline_wav(d)
        if wav is None:
            wav = self._request("GET", d["audio_url"]).content
        return self._speech(d, wav, text, lang)

    async def asynthesize(
        self,
        text: str,
        *,
        lang: str,
        voice: str | None = None,
        response_format: str | None = None,
    ) -> Speech:
        self._check_lang(lang)
        fmt = self._speech_format(response_format)
        if fmt != "wav":
            r = await self._arequest(
                "POST",
                self._v1("/audio/speech"),
                json=self._speech_body(text, voice, fmt),
                headers_override=self._audio_headers,
            )
            return self._encoded(r, text, lang, fmt)
        d = (await self._arequest("POST", "/tts_bci", **self._tts_kw(text, voice))).json()
        wav = self._inline_wav(d)
        if wav is None:
            wav = (await self._arequest("GET", d["audio_url"])).content
        return self._speech(d, wav, text, lang)

    # ---- streamed speech: POST /v1/audio/speech, response_format=pcm ---------------------------
    def _stream_error(self, resp: httpx.Response, attempt: int) -> float:
        """An error status on a stream: the delay before the next attempt, or raise."""
        if resp.status_code in _RETRY_STATUS and attempt < self.max_retries:
            return self._delay(attempt, resp)
        self._finish(resp)
        raise AssertionError("unreachable")  # pragma: no cover

    @staticmethod
    def _stream_rate(resp: httpx.Response) -> int:
        return _header_int(resp, "x-sample-rate") or PCM_SAMPLE_RATE

    def synthesize_stream(
        self, text: str, *, lang: str, voice: str | None = None, chunk_ms: int = 200
    ) -> Iterator[SpeechChunk]:
        """Speak ``text`` and yield 16-bit mono PCM while the server is still synthesising.

        A request that fails before any audio arrived is retried like any other; once audio has
        started, a broken connection raises :class:`IvoireConnectionError`.
        """
        self._check_lang(lang)
        path = self._v1("/audio/speech")
        self._require_key(path, self._own_client)
        body = self._speech_body(text, voice, "pcm")
        idem = str(uuid.uuid4())
        for attempt in range(self.max_retries + 1):
            started = False
            t0 = time.perf_counter()
            try:
                with self.client.stream(
                    "POST", self._url(path), headers=self._audio_headers(idem), json=body
                ) as resp:
                    self._log("POST", path, attempt, t0, resp, "")
                    if resp.status_code >= 400:
                        resp.read()
                        delay = self._stream_error(resp, attempt)
                    else:
                        self._note(resp)
                        self._count({"characters": len(text)})
                        cut = _PcmCutter(self._stream_rate(resp), lang, chunk_ms)
                        for data in resp.iter_bytes():
                            for chunk in cut.feed(data):
                                started = True
                                yield chunk
                        yield from cut.flush()
                        return
            except httpx.TransportError as e:
                self._log("POST", path, attempt, t0, None, type(e).__name__)
                if started or attempt >= self.max_retries:
                    raise self._unreachable(e) from None
                delay = self._delay(attempt, None)
            time.sleep(delay)

    async def asynthesize_stream(
        self, text: str, *, lang: str, voice: str | None = None, chunk_ms: int = 200
    ) -> AsyncIterator[SpeechChunk]:
        self._check_lang(lang)
        path = self._v1("/audio/speech")
        self._require_key(path, self._own_aclient)
        body = self._speech_body(text, voice, "pcm")
        idem = str(uuid.uuid4())
        for attempt in range(self.max_retries + 1):
            started = False
            t0 = time.perf_counter()
            try:
                async with self.async_client.stream(
                    "POST", self._url(path), headers=self._audio_headers(idem), json=body
                ) as resp:
                    self._log("POST", path, attempt, t0, resp, "")
                    if resp.status_code >= 400:
                        await resp.aread()
                        delay = self._stream_error(resp, attempt)
                    else:
                        self._note(resp)
                        self._count({"characters": len(text)})
                        cut = _PcmCutter(self._stream_rate(resp), lang, chunk_ms)
                        async for data in resp.aiter_bytes():
                            for chunk in cut.feed(data):
                                started = True
                                yield chunk
                        for chunk in cut.flush():
                            yield chunk
                        return
            except httpx.TransportError as e:
                self._log("POST", path, attempt, t0, None, type(e).__name__)
                if started or attempt >= self.max_retries:
                    raise self._unreachable(e) from None
                delay = self._delay(attempt, None)
            await asyncio.sleep(delay)

    def speak_english(self, text: str) -> dict[str, Any]:
        """``POST /speak_bci``: English text -> French, Baoulé text and an ``audio_url``."""
        r: dict[str, Any] = self._request(
            "POST", "/speak_bci", json={"text": text, "use_phrasebook": self.use_phrasebook}
        ).json()
        return r

    def listen_english(self, audio: bytes, translate: bool = True) -> dict[str, Any]:
        """``POST /listen_eng``: English speech -> text (and Baoulé, if ``translate``)."""
        r: dict[str, Any] = self._request(
            "POST", "/listen_eng", files=self._files(audio), data={"translate": int(translate)}
        ).json()
        return r

    def agent_text(
        self, *, fra: str | None = None, eng: str | None = None, conv: str | None = None
    ) -> dict[str, Any]:
        """``POST /agent_text``: the server's own LLM agent (French or English in; Baoulé reply)."""
        if not (fra or eng):
            raise ValueError("pass fra= or eng=")
        payload: dict[str, Any] = {"fra": fra} if fra else {"eng": eng}
        if conv:
            payload["conv"] = conv
        r: dict[str, Any] = self._request("POST", "/agent_text", json=payload).json()
        return r

    def fetch_audio(self, audio_url: str) -> bytes:
        """Download a generated clip (``audio_url`` values are relative to the base URL)."""
        return self._request("GET", audio_url).content

    # ---- translation -------------------------------------------------------------------------
    def _fallback(
        self, texts: list[str], source: str, target: str, style: str
    ) -> list[Translation]:
        """Servers without ``/v1/translate``: English -> French/Baoulé via ``/speak_bci`` (everyday)."""
        if source == "eng" and target in ("fra", "bci") and style == "everyday":
            res = []
            for t in texts:
                d = self.speak_english(t)
                via: list[tuple[str, str]] = [("fra", d.get("fra", ""))]
                if target == "bci":
                    via.append(("bci", d.get("bci", "")))
                res.append(
                    Translation(
                        text=via[-1][1],
                        source=source,
                        target=target,
                        source_text=t,
                        style=style,
                        via=tuple(via),
                        timings_ms=dict(d.get("timings_ms") or {}),
                    )
                )
            return res
        raise IvoireUnsupportedError(
            f"the server at {self.base_url} has no POST /v1/translate endpoint, so "
            f"{source}->{target} text translation is not available remotely (only "
            "English->French/Baoulé via /speak_bci). Use a server version with /v1/translate "
            "(the hosted API has it)."
        )

    def _model_for(self, model: str | None, source: str, target: str) -> str | None:
        """The translator for one call; the fast one gives way to the default for English."""
        chosen = resolve_translate_model(model) if model is not None else self.translate_model
        if chosen in _FAST_MODELS and "eng" in (source, target):
            return None
        return chosen

    def _plan(
        self, texts: list[str], source: str, target: str, style: str, model: str | None
    ) -> _TranslatePlan:
        return _TranslatePlan(
            texts,
            source,
            target,
            style,
            self.style_aliases.get(style),
            self._model_for(model, source, target),
        )

    def translate(
        self,
        texts: Sequence[str],
        *,
        source: str,
        target: str,
        style: str = "everyday",
        model: str | None = None,
    ) -> list[Translation]:
        """Translate ``texts`` with ``POST /v1/translate`` (batched, long texts split).

        ``model`` overrides :attr:`translate_model` for this call (``"mini"``, ``"default"`` or
        a model id).
        """
        texts = list(texts)
        pivot_path(source, target)  # validates source != target
        if not texts:
            return []
        if self._has_translate is not False:
            plan = self._plan(texts, source, target, style, model)
            try:
                for batch in plan.batches:
                    r = self._request("POST", self._v1("/translate"), json=plan.payload(batch))
                    d = r.json()
                    self._count(d.get("usage"))
                    plan.add(batch, d, _request_id(r))
            except IvoireAPIError as e:
                if not _endpoint_missing(e):
                    raise
                self._has_translate = False
            else:
                self._has_translate = True
                return plan.results()
        return self._fallback(texts, source, target, style)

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
        pivot_path(source, target)
        if not texts:
            return []
        if self._has_translate is not False:
            plan = self._plan(texts, source, target, style, model)
            try:
                for batch in plan.batches:
                    r = await self._arequest(
                        "POST", self._v1("/translate"), json=plan.payload(batch)
                    )
                    d = r.json()
                    self._count(d.get("usage"))
                    plan.add(batch, d, _request_id(r))
            except IvoireAPIError as e:
                if not _endpoint_missing(e):
                    raise
                self._has_translate = False
            else:
                self._has_translate = True
                return plan.results()
        return await asyncio.to_thread(self._fallback, texts, source, target, style)

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    async def aclose(self) -> None:
        self.close()
        if self._aclient is not None:
            await self._aclient.aclose()
            self._aclient = None


def _tts_body(text: str, voice: str | None) -> dict[str, Any]:
    """``/tts_bci`` body; ``voice`` is sent only when chosen (the API's default voice otherwise)."""
    return {"bci": text} if voice is None else {"bci": text, "voice": voice}


class _PcmCutter:
    """Regroups a byte stream of 16-bit mono PCM into chunks of whole samples."""

    def __init__(self, sample_rate: int, lang: str, chunk_ms: int) -> None:
        self.sample_rate, self.lang = sample_rate, lang
        self.step = max(2, int(sample_rate * max(chunk_ms, 10) / 1000) * 2)
        self.buf = bytearray()
        self.index = 0

    def _chunk(self, data: bytes) -> SpeechChunk:
        chunk = SpeechChunk(
            audio=data, sample_rate=self.sample_rate, lang=self.lang, index=self.index
        )
        self.index += 1
        return chunk

    def feed(self, data: bytes) -> list[SpeechChunk]:
        self.buf += data
        out: list[SpeechChunk] = []
        while len(self.buf) >= self.step:
            out.append(self._chunk(bytes(self.buf[: self.step])))
            del self.buf[: self.step]
        return out

    def flush(self) -> list[SpeechChunk]:
        n = len(self.buf) - len(self.buf) % 2
        if not n:
            return []
        data = bytes(self.buf[:n])
        self.buf.clear()
        return [self._chunk(data)]
