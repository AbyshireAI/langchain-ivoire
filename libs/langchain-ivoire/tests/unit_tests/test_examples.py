"""The offline examples run as written (scripted model, fake backend, no network)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def _load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_toolkit_agent(capsys: pytest.CaptureFixture[str]) -> None:
    messages = _load("toolkit_agent").main([])
    assert messages[-1].content == "On dit : « Bla di like. »"
    assert "tools: ivoire_translate, ivoire_phrasebook" in capsys.readouterr().out


def test_streaming_voice(tmp_path: Path) -> None:
    out = tmp_path / "reply.wav"
    chunks = _load("streaming_voice").main(["--out", str(out)])
    assert len(chunks) > 1 and out.read_bytes()[:4] == b"RIFF"


def test_translating_retriever() -> None:
    (doc,) = _load("translating_retriever").main()
    assert doc.metadata["ivoire"]["query"] == "J'ai faim, où manger ?"
    assert "faim" in doc.metadata["ivoire"]["original"]
