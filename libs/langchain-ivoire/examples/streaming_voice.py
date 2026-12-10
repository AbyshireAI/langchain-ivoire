"""A spoken Baoulé reply with a short wait: stream the chat model, speak each sentence at once.

``with_language(...).stream()`` yields the reply one translated sentence at a time, and
``IvoireSpeaker.stream_speech()`` yields each sentence's audio as PCM chunks. The first sound is
ready after the model's first sentence, not after its whole answer.

Offline (scripted model, fake backend; writes ``reply.wav``)::

    python examples/streaming_voice.py

With a real model and the hosted API (the voice is by approval)::

    export IVOIRE_API_KEY=...
    python examples/streaming_voice.py --model provider:model
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from langchain_ivoire import FakeBackend, IvoireSpeaker, RemoteBackend, SpeechChunk, with_language
from langchain_ivoire.audio import chunks_to_speech

QUESTION = "N tɛ, an ti sɛn?"  # "Hello, how are you?"


def offline_setup() -> tuple[Any, Any]:
    model = GenericFakeChatModel(messages=iter([AIMessage("Je vais bien. Merci beaucoup !")]))
    backend = FakeBackend(
        translations={
            ("bci", "fra", QUESTION): "Bonjour, comment allez-vous ?",
            ("fra", "bci", "Je vais bien."): "N liɛ yo'a kpa.",
            ("fra", "bci", "Merci beaucoup !"): "N yo kpa !",
        }
    )
    return model, backend


def main(argv: Sequence[str] | None = None) -> list[SpeechChunk]:
    ap = argparse.ArgumentParser(description="Streamed Baoulé voice reply")
    ap.add_argument("--model", help="provider:model for init_chat_model (default: offline)")
    ap.add_argument("--question", default=QUESTION)
    ap.add_argument("--out", default="reply.wav")
    args = ap.parse_args(argv)

    if args.model:
        from langchain.chat_models import init_chat_model

        model: Any = init_chat_model(args.model)
        backend: Any = RemoteBackend(translate_model="mini")  # the fast translator
    else:
        model, backend = offline_setup()

    chat = with_language(model, lang="bci", backend=backend, max_sentences=3)
    speaker = IvoireSpeaker(lang="bci", backend=backend)

    start = time.perf_counter()
    audio: list[SpeechChunk] = []
    for piece in chat.stream(args.question):
        sentence = str(piece.content).strip()
        if not sentence:
            continue
        for chunk in speaker.stream_speech(sentence):
            if not audio:
                print(f"first sound after {time.perf_counter() - start:.2f} s")
            audio.append(chunk)  # a real application writes chunk.audio to the sound card here
        print(f"  {sentence}")

    if args.out:
        saved = chunks_to_speech(audio).save(args.out)
        print(f"{sum(c.audio_s for c in audio):.1f} s of speech written to {saved}")
    return audio


if __name__ == "__main__":
    main()
