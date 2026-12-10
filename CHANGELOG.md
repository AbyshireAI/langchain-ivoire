# Changelog

All notable changes to `langchain-ivoire` are documented here. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0,
minor versions may contain breaking changes; deprecated APIs keep working, with a warning, for at
least one minor release.

## [Unreleased]

## [0.1.0a4] - 2026-12-10

Fourth preview. Everything below is additive: the public API of `0.1.0a3` is unchanged
(`tests/unit_tests/test_backward_compat.py` holds that line).

### Added

- A second voice. `IvoireSpeaker(voice=...)` and `IvoireSpeakTool(voice=...)` choose Kouassi
  (`"kouassi"`, the default voice) or Konan (`"konan"`, a deeper voice); `"akissi"` (the earlier
  name of the default voice) is a deprecated alias of Kouassi, and the ids `"female"` and `"male"` are
  also accepted. `voice` is sent to `/tts_bci` and `/audio/speech` only when it is set, so
  nothing changes for existing code. `IvoireBackend.synthesize()` / `asynthesize()` take an optional
  `voice`; backends written without it keep working with the default voice.
- **Streaming speech.** `IvoireSpeaker.stream_speech()` / `astream_speech()` yield `SpeechChunk`s
  (16-bit mono PCM) as the audio is produced, so playback can start before the clip is finished.
  `RemoteBackend` and `OpenRouterBackend` stream from `/v1/audio/speech`; every other backend is
  cut into chunks from its WAV. `IvoireBackend.synthesize_stream()` / `asynthesize_stream()` are
  the backend methods. `langchain_ivoire.audio` gains `chunks_to_speech`, `pcm_to_wav` and
  `wav_to_pcm`.
- **Streaming chat.** `with_language(...).stream()` / `.astream()` yield the reply one translated
  sentence at a time instead of one chunk at the end; the last chunk carries
  `response_metadata["ivoire"]`. `invoke()` is unchanged.
- **The fast translator.** `IvoireTranslator(model="mini")` and `RemoteBackend(translate_model="mini")`
  use `abyshire/translate-baoule-mini` (Baoulé and French only; the default translator is used
  for English automatically). `IvoireBackend.translate()` takes an optional `model`, sent only
  when set.
- **Batched translation.** `IvoireTranslator.batch()` / `abatch()` send one request per direction
  and style (32 texts per request on the remote API) instead of one request per text.
- **`IvoireToolkit`**: the agent tools on one shared backend, with `ivoire_phrasebook`
  (`IvoirePhrasebookTool`, looks up checked phrases by sound or meaning) and `ivoire_languages`
  (`IvoireLanguagesTool`). The translate tool takes an optional `style`. With
  `handle_errors=True` (the toolkit's default) a failed call returns a short tool message to the
  model instead of raising. `get_tools()` gains `phrasebook=` and `handle_errors=`.
- **`create_ivoire_agent(model, tools)`**: `create_agent` with `IvoireLanguageMiddleware` in one
  call.
- **`IvoireTranslatingRetriever`**: ask any French (or English) retriever in Baoulé; optionally
  translates the passages back.
- **`CachedBackend`**: an in-memory cache (LRU, optional TTL) around any backend for translation,
  embeddings and, on request, speech; a batch only sends the texts that are not cached.
- **Audio formats.** `IvoireSpeaker(response_format="mp3" | "opus" | "flac")` and
  `IvoireSpeakTool(audio_format=...)`; WAV stays the default.
- **Quota and usage.** `RemoteBackend.rate_limit` (`RateLimit(limit, remaining)` from the last
  answer), `RemoteBackend.usage` / `reset_usage()`, and `limit` / `remaining` on
  `IvoireRateLimitError`.
- `Phrasebook.search()`: several candidates by sound or by French/English meaning.
- `FakeBackend.embed()`: deterministic vectors, so `IvoireEmbeddings` and vector stores work in
  offline tests.
- `IvoireTranscriber` accepts a standard audio content block as input.
- `RemoteBackend(timeout=httpx.Timeout(...))`, `transcribe_translations=False` (skip the French
  and English the server adds to a transcript) and `inline_audio=False`.
- Debug logging on the `langchain_ivoire` logger: one line per request (method, path, status,
  duration, request id); never keys, texts or audio.
- Examples: `toolkit_agent.py`, `streaming_voice.py`, `translating_retriever.py` (all run offline).
- Tests: the old public API as documented in the `0.1.0a3` README, the standard `langchain-tests`
  suites for the new tools and for embeddings, and opt-in live tests for the hosted API.

### Changed

- **Speech takes one request instead of two.** `RemoteBackend.synthesize()` asks for the audio in
  the answer itself and falls back to downloading `audio_url` when the server does not send it.
- **A missing key fails before the request.** With the hosted API and no key, calls raise
  `IvoireAuthenticationError` (code `missing_api_key`) with instructions, instead of a 401 after a
  round trip. Self-hosted URLs, public routes (`/health`, `/v1/models`) and backends given their
  own HTTP client are not affected.
- `FakeBackend.embed()` now returns vectors instead of raising `NotImplementedError`; a backend
  without embeddings (the `IvoireBackend` default) still raises.
- The README is organised around a quick start and recipes, in English and French.
- The vendored API contract lists the fast translator and the `model` field of `/v1/translate`.

### Fixed

- `mypy --strict` is clean on the package and the tests.

## [0.1.0a3] - 2026-10-16

Third preview. The package is an API client: the models are served through the
Abyshire API only.

### Added

- `OpenRouterBackend` (`backend="openrouter"`): the components over the OpenAI-compatible API.
  Translation (`/chat/completions`, direction and style in a `system` message and a `translation`
  field) works through OpenRouter with `OPENROUTER_API_KEY` (coming soon). Speech recognition
  (`/audio/transcriptions`), the voice (`/audio/speech`) and embeddings (`/embeddings`) are
  available by approval through the Abyshire API (`base_url=`, `IVOIRE_API_KEY`); through
  OpenRouter they raise `IvoireApprovalRequiredError` unless a granted model id is configured.
  Model ids default to `abyshire/translate-baoule`, `abyshire/listen-baoule`,
  `abyshire/speak-baoule` and `abyshire/embed-baoule`.
- `IvoireEmbeddings`: Baoulé and French search embeddings as a LangChain `Embeddings` (by approval).
- `IvoireApprovalRequiredError`, and `IvoireBackend.embed()` / `aembed()` (optional capability).
- `ivoire-mcp --backend openrouter`.
- The problem code `model_not_found` maps to `IvoireNotFoundError`.
- Benchmarks record the latency of every request (p50, p90, mean and max).
- `ATTRIBUTION.md`: credits for third-party material under Creative Commons Attribution licences.

### Changed

- **The default base URL is the hosted API, `https://api.abyshire.ci`** (was a preview address).
  `RemoteBackend` and `IvoireEmbeddings` use it unless `base_url=` or `IVOIRE_BASE_URL` says
  otherwise. The OpenAI-compatible client adds `/v1` when the base URL has none.
- The vendored API contract (`tests/contract/openapi_v1.json`) is refreshed to API 2.0.0 (native and
  OpenAI-compatible routes); `/listen_eng` and `/agent_text` are not part of the hosted API.
- Error messages read OpenAI-style `{"error": {"message": ...}}` bodies.
- Model ids name the service first and the language last, so other languages fit later:
  `abyshire/translate-baoule`, `abyshire/listen-baoule`, `abyshire/speak-baoule` and
  `abyshire/embed-baoule`.
- Benchmarks re-measured through the hosted API (16 Oct 2026): test-set scores and request latency;
  see `docs/benchmarks.md`.

### Removed

- The offline option is not part of the public package (no `local` extra); use the hosted API.

## [0.1.0a2] - 2026-10-15

Second preview.

### Changed

- **Breaking:** the third translation style is now called `formal` (`STYLES` is
  `("everyday", "tale", "formal")`), in the components, the MCP server, the benchmark script and the
  vendored API contract.

### Added

- `RemoteBackend(style_aliases=...)`: send a style under another name to a server that names it
  differently; `Translation.style` keeps the caller's name. An optional JSON settings file
  (`IVOIRE_SETTINGS`, else `%APPDATA%\langchain-ivoire\settings.json` on Windows or
  `~/.config/langchain-ivoire/settings.json`) can hold them in its `"remote"` section.

## [0.1.0a1] - unreleased (set the date when tagging `v0.1.0a1`)

First public release, as a **preview** (alpha). API access is by request, and interfaces may change
before 0.1.0.

### Added

- `IvoireLanguageMiddleware` for `langchain.agents.create_agent`: translates the user's Baoulé to
  French before the agent (`before_agent`), gives the model a French view with a short French
  system hint (`wrap_model_call`), and translates the final answer back (`after_agent`), keeping
  the French in `additional_kwargs["ivoire"]`. Sync and async. Tool calls stay in French.
- Remote translation through `POST /v1/translate`: batches of at most 32 texts, long texts split at
  sentence ends, the `style` parameter, `Translation.metadata` with `request_id`, `model` and
  `usage`. `RemoteBackend.languages()` and `.models()` (`GET /v1/languages`, `GET /v1/models`).
- Typed RFC 9457 problem+json errors: `IvoireInvalidRequestError`, `IvoireTooLargeError`,
  `IvoireUnsupportedLanguageError`, `IvoireUpstreamUnavailableError`, `IvoireIdempotencyConflictError`
  (409); every API error carries the
  problem `code`, `title`, `detail` and the `X-Request-Id`.
- `Idempotency-Key` on every POST (stable across retries); `Retry-After` as seconds or an HTTP date.
- `langchain_ivoire.audio`: `to_audio_block()` / `from_audio_block()` for LangChain audio content
  blocks, and a guarded URL downloader.
- `ivoire-mcp`, an MCP server (`[mcp]` extra, official MCP Python SDK 2.x) with
  `ivoire_transcribe`, `ivoire_translate`, `ivoire_speak` (MCP audio content) and
  `ivoire_languages`, over stdio or streamable HTTP.
- API contract tests against a vendored copy of the server's OpenAPI 3.1 spec
  (`tests/contract/openapi_v1.json`, API 1.1.0): endpoints, methods, query parameters, headers and
  request bodies the client sends, and every response fixture (including problem+json errors),
  validated with jsonschema (test-only dependency).
- The problem codes `method_not_allowed` (405) and `length_required` (411) from the spec map to
  `IvoireNotFoundError` and `IvoireInvalidRequestError`.
- `benchmarks/`: chrF++ and CER/WER scoring with bootstrap 95% CIs and a public sample manifest.
- CI (ruff, mypy --strict, tests on Python 3.10–3.14 × Linux/Windows/macOS, lowest-direct versions,
  `[mcp]` extra, 85% coverage gate), a trusted-publishing release workflow with attestations and a
  CycloneDX SBOM, Dependabot, pre-commit, `SECURITY.md`, `CONTRIBUTING.md`, and a docs skeleton
  (mkdocs-material + mkdocstrings).

### Changed

- **Breaking:** `IvoireTranscribeTool` no longer accepts `file_path`. It takes `audio_base64`, an
  `audio` content block or a public `audio_url`, or reads the latest audio block from the agent
  state through `ToolRuntime`.
- **Breaking:** `IvoireSpeakTool`'s artifact is now a standard audio content block (JSON) instead of
  a `Speech` object.
- **Breaking:** the voice graph's `reply_audio` is an audio content block; the `audio` input also
  takes a block or base64 text.
- Backends are async-first: implement either the sync or the async method of each capability.
  `RemoteBackend` rebuilds its async HTTP client when used from a new event loop.
- `with_language` / `IvoireLanguageChat` share the pivot code with the middleware; the default
  hint mentions the `max_sentences` cap.
- Requires `langchain>=1.4,<2`, `langchain-core>=1.6,<2`, `langgraph>=1.2,<2`.

### Removed

- LAN addresses and local paths from defaults, docstrings, tests and the sdist. Integration tests
  read the server only from `IVOIRE_TEST_BASE_URL`.

### Security

- Unit tests block the network (pytest-socket). The transcribe tool and MCP server refuse local file
  paths and private-network URLs.

[Unreleased]: https://github.com/AbyshireAI/langchain-ivoire/compare/v0.1.0a4...HEAD
[0.1.0a4]: https://github.com/AbyshireAI/langchain-ivoire/compare/v0.1.0a3...v0.1.0a4
[0.1.0a3]: https://github.com/AbyshireAI/langchain-ivoire/compare/v0.1.0a2...v0.1.0a3
[0.1.0a2]: https://github.com/AbyshireAI/langchain-ivoire/compare/v0.1.0a1...v0.1.0a2
[0.1.0a1]: https://github.com/AbyshireAI/langchain-ivoire/releases/tag/v0.1.0a1
