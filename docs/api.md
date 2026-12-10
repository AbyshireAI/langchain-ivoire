# API reference

## Middleware and chat

::: langchain_ivoire.middleware.IvoireLanguageMiddleware

::: langchain_ivoire.chat.with_language

::: langchain_ivoire.chat.IvoireLanguageChat
    options:
      members: false

::: langchain_ivoire.agent.create_ivoire_agent

## Components

::: langchain_ivoire.transcriber.IvoireTranscriber
    options:
      members: false

::: langchain_ivoire.translator.IvoireTranslator
    options:
      members: [translate_texts, atranslate_texts, batch, abatch]

::: langchain_ivoire.speaker.IvoireSpeaker
    options:
      members: [stream_speech, astream_speech]

::: langchain_ivoire.retrievers.IvoireTranslatingRetriever
    options:
      members: false

## Tools

::: langchain_ivoire.tools
    options:
      members: [IvoireToolkit, IvoireTranslateTool, IvoirePhrasebookTool, IvoireTranscribeTool, IvoireSpeakTool, IvoireLanguagesTool, get_tools]

## Voice agent

::: langchain_ivoire.graph.create_voice_agent

## Audio content blocks

::: langchain_ivoire.audio

## Backends

::: langchain_ivoire.backends.base.IvoireBackend

::: langchain_ivoire.backends.remote.RemoteBackend
    options:
      members: [translate, synthesize_stream, asynthesize_stream, languages, models, health, reset_usage]

::: langchain_ivoire.backends.cache.CachedBackend
    options:
      members: [stats, clear]

::: langchain_ivoire.backends.openrouter.OpenRouterBackend
    options:
      members: [translate, transcribe, synthesize, embed]

::: langchain_ivoire.backends.fake.FakeBackend

## MCP server

::: langchain_ivoire.mcp_server

## Results and errors

::: langchain_ivoire.types

::: langchain_ivoire.exceptions
