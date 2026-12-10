"""An agent that calls the Baoulé tools itself: ``IvoireToolkit`` with ``create_agent``.

The agent decides when to look up a checked phrase, translate or speak. All tools share one
backend, and a failed call comes back to the model as a short message instead of an exception.

Offline (scripted model, fake backend; no key, no network)::

    python examples/toolkit_agent.py

With a real model and the hosted API::

    export IVOIRE_API_KEY=...        # API key from Abyshire
    export <PROVIDER>_API_KEY=...    # your model provider's key
    python examples/toolkit_agent.py --model provider:model
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage

from langchain_ivoire import CachedBackend, FakeBackend, IvoireToolkit, RemoteBackend

PHRASES = [
    {"id": "come_and_eat", "bci": "Bla di like.", "fra": "Venez manger.", "eng": "Come and eat."},
    {"id": "good_evening", "bci": "Nnɔsua kpalɛ.", "fra": "Bonsoir.", "eng": "Good evening."},
]
QUESTION = "Comment dit-on « venez manger » en baoulé ?"


class ScriptedModel(GenericFakeChatModel):
    """Stands in for an LLM offline: looks the phrase up, then answers."""

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Any:
        return self


def offline_model() -> ScriptedModel:
    call = {"name": "ivoire_phrasebook", "args": {"query": "venez manger"}, "id": "1"}
    return ScriptedModel(
        messages=iter(
            [
                AIMessage(content="", tool_calls=[call]),
                AIMessage(content="On dit : « Bla di like. »"),
            ]
        )
    )


def main(argv: Sequence[str] | None = None) -> list[Any]:
    ap = argparse.ArgumentParser(description="Agent with the Baoulé toolkit")
    ap.add_argument("--model", help="provider:model for init_chat_model (default: offline)")
    ap.add_argument("--question", default=QUESTION)
    args = ap.parse_args(argv)

    if args.model:
        from langchain.chat_models import init_chat_model

        model: Any = init_chat_model(args.model)
        backend: Any = CachedBackend(RemoteBackend())  # key from IVOIRE_API_KEY
    else:
        model, backend = offline_model(), FakeBackend()

    toolkit = IvoireToolkit(lang="bci", backend=backend, phrasebook=PHRASES, include_speech=False)
    tools = toolkit.get_tools()
    print("tools:", ", ".join(t.name for t in tools))

    agent = create_agent(model, tools=tools)
    out = agent.invoke({"messages": [HumanMessage(args.question)]})
    for m in out["messages"]:
        print(f"{m.type:>5}: {m.content or getattr(m, 'tool_calls', '')}")
    return list(out["messages"])


if __name__ == "__main__":
    main()
