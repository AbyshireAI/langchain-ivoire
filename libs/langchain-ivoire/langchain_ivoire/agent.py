"""``create_ivoire_agent``: a tool-calling agent that is spoken to, and answers, in Baoulé."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain.agents import create_agent

from langchain_ivoire._languages import resolve_language
from langchain_ivoire.backends import BackendLike
from langchain_ivoire.middleware import IvoireLanguageMiddleware
from langchain_ivoire.translator import IvoireTranslator

__all__ = ["create_ivoire_agent"]


def create_ivoire_agent(
    model: Any,
    tools: Sequence[Any] = (),
    *,
    lang: str = "bci",
    style: str = "everyday",
    translate_model: str | None = None,
    backend: BackendLike = None,
    api_key: str | None = None,
    base_url: str | None = None,
    translator: IvoireTranslator | None = None,
    system_hint: str | bool | None = True,
    max_sentences: int | None = 2,
    middleware: Sequence[Any] = (),
    **kwargs: Any,
) -> Any:
    """Build a ``langchain.agents.create_agent`` agent that talks in ``lang``.

    The agent and its tools work in French; :class:`~langchain_ivoire.IvoireLanguageMiddleware`
    translates the user's messages on the way in and the final answer on the way out. This is
    the one-call form of adding that middleware yourself.

    Example:
        .. code-block:: python

            from langchain_ivoire import create_ivoire_agent

            agent = create_ivoire_agent("provider:model", tools=[get_weather])
            out = agent.invoke({"messages": [{"role": "user", "content": "N tɛ, an ti sɛn?"}]})
            out["messages"][-1].content                               # Baoulé
            out["messages"][-1].additional_kwargs["ivoire"]["fra"]    # the French behind it

    Args:
        model: a chat model, or a ``provider:model`` id that ``init_chat_model`` accepts.
        tools: your tools; they are called with French arguments.
        lang: the Ivorian language (``"bci"``).
        style: translation register (``"everyday"``, ``"tale"`` or ``"formal"``).
        translate_model: the translator (``"mini"`` = the fast one); see
            :class:`~langchain_ivoire.IvoireTranslator`.
        backend: translation backend (default: the remote API).
        api_key: See ``backend``.
        base_url: See ``backend``.
        translator: a ready translator (overrides the backend options).
        system_hint: see :class:`~langchain_ivoire.IvoireLanguageMiddleware`.
        max_sentences: keep at most this many sentences of the final reply.
        middleware: more middleware, run after the language middleware.
        **kwargs: passed to ``create_agent`` (``system_prompt``, ``checkpointer``, ...).

    Returns:
        The compiled agent graph.
    """
    code = resolve_language(lang).code
    if translator is None:
        translator = IvoireTranslator(
            code,
            style=style,
            backend=backend,
            api_key=api_key,
            base_url=base_url,
            model=translate_model,
        )
    language = IvoireLanguageMiddleware(
        code,
        style=style,
        translator=translator,
        system_hint=system_hint,
        max_sentences=max_sentences,
    )
    return create_agent(model, tools=list(tools), middleware=[language, *middleware], **kwargs)
