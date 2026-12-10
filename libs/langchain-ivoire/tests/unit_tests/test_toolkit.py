"""The toolkit, the new tools, error handling for agents, the retriever and the agent helper."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from langchain.agents import create_agent
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import BaseToolkit, ToolException
from langchain_tests.unit_tests import ToolsUnitTests

from langchain_ivoire import (
    FakeBackend,
    IvoireLanguagesTool,
    IvoirePhrasebookTool,
    IvoireRateLimitError,
    IvoireSpeakTool,
    IvoireToolkit,
    IvoireTranslateTool,
    IvoireTranslatingRetriever,
    IvoireTranslator,
    Phrasebook,
    create_ivoire_agent,
    get_tools,
)
from tests.unit_tests._fakes import ToolCallingFake

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
BOOK = FIXTURES / "phrasebook_bci.json"


class TestPhrasebookToolStandard(ToolsUnitTests):
    @property
    def tool_constructor(self) -> type[IvoirePhrasebookTool]:
        return IvoirePhrasebookTool

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        return {"lang": "bci", "backend": FakeBackend(), "phrasebook": str(BOOK)}

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"query": "good evening"}


class TestLanguagesToolStandard(ToolsUnitTests):
    @property
    def tool_constructor(self) -> type[IvoireLanguagesTool]:
        return IvoireLanguagesTool

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        return {"lang": "bci", "backend": FakeBackend()}

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {}


# ---- the phrasebook: search by sound or by meaning ----------------------------------------------
def test_phrasebook_search_by_meaning_and_by_sound() -> None:
    book = Phrasebook.from_json(BOOK)
    by_meaning = book.search("Good evening")
    assert by_meaning and by_meaning[0].phrase.id == "02_good_evening"
    assert by_meaning[0].score >= 0.9
    french = book.search("bonne soirée", limit=1)
    assert [m.phrase.id for m in french] == ["02_good_evening"]
    heard = book.search("nnosua kpale")
    assert heard[0].phrase.id == "02_good_evening"
    assert book.search("") == [] and book.search("zzzz qqqq xxxx") == []
    assert len(book.search("good", limit=2, min_score=0.0)) == 2


def test_phrasebook_tool_returns_checked_phrases_as_json() -> None:
    tool = IvoirePhrasebookTool(phrasebook=str(BOOK), backend=FakeBackend())
    rows = json.loads(tool.invoke({"query": "Good evening", "limit": 1}))
    assert rows[0]["bci"] == "Nnɔsua kpalɛ." and rows[0]["eng"] == "Good evening."
    assert rows[0]["score"] >= 0.9
    assert "ivoire_translate" in tool.invoke({"query": "zzzz qqqq xxxx"})
    with pytest.raises(ValueError, match="phrasebook"):
        IvoirePhrasebookTool(backend=FakeBackend())


async def test_languages_tool_lists_languages_and_registers() -> None:
    tool = IvoireLanguagesTool(backend=FakeBackend())
    info = json.loads(tool.invoke({}))
    assert info["styles"] == ["everyday", "tale", "formal"]
    assert info["languages"][0]["code"] == "bci"
    assert json.loads(await tool.ainvoke({})) == info


# ---- the translate tool takes a register --------------------------------------------------------
async def test_translate_tool_style_argument(fake: FakeBackend) -> None:
    tool = IvoireTranslateTool(backend=fake, style="formal")
    args = {"text": "Venez manger.", "source_lang": "fra", "target_lang": "bci"}
    assert tool.invoke(args) == "Bla di like."
    assert fake.calls[-1][1]["style"] == "formal"
    await tool.ainvoke({**args, "style": "Tale"})
    assert fake.calls[-1][1]["style"] == "tale"
    props = tool.tool_call_schema.model_json_schema()["properties"]  # type: ignore[union-attr]
    assert set(props) == {"text", "source_lang", "target_lang", "style"}
    with pytest.raises(ValueError, match="style"):
        tool.invoke({**args, "style": "poetic"})


# ---- failures an agent can read -----------------------------------------------------------------
class Limited(FakeBackend):
    def translate(self, texts: Any, **kw: Any) -> Any:
        raise IvoireRateLimitError("slow down", status_code=429, retry_after=12.0)

    async def atranslate(self, texts: Any, **kw: Any) -> Any:
        raise IvoireRateLimitError("slow down", status_code=429)


async def test_errors_raise_by_default_and_become_tool_messages_on_request() -> None:
    args = {"text": "Venez manger.", "source_lang": "fra", "target_lang": "bci"}
    strict = IvoireTranslateTool(backend=Limited())
    with pytest.raises(IvoireRateLimitError):
        strict.invoke(args)

    soft = IvoireTranslateTool(backend=Limited(), handle_errors=True)
    said = soft.invoke(args)
    assert said == "The Ivorian-language service is rate limited. Retry in about 12 s."
    assert "Retry shortly" in await soft.ainvoke(args)
    assert "Unknown Ivorian language 'xx'" in soft.invoke({**args, "target_lang": "xx"})
    msg = soft.invoke({"type": "tool_call", "name": soft.name, "id": "c1", "args": args})
    assert isinstance(msg, ToolMessage) and msg.status == "error"
    with pytest.raises(ToolException):
        soft._run("Venez manger.", "fra", "bci")


def test_speak_tool_audio_format(fake: FakeBackend) -> None:
    tool = IvoireSpeakTool(backend=fake, audio_format="wav")
    msg = tool.invoke({"type": "tool_call", "name": tool.name, "id": "c1", "args": {"text": "a"}})
    assert msg.artifact["mime_type"] == "audio/wav"
    assert tool.response_format == "content_and_artifact"


# ---- the toolkit --------------------------------------------------------------------------------
def test_toolkit_builds_the_tools_on_one_backend(fake: FakeBackend) -> None:
    kit = IvoireToolkit(backend=fake, phrasebook=str(BOOK), include_languages=True, voice="konan")
    assert isinstance(kit, BaseToolkit)
    tools = kit.get_tools()
    assert [t.name for t in tools] == [
        "ivoire_translate",
        "ivoire_phrasebook",
        "ivoire_transcribe",
        "ivoire_speak",
        "ivoire_languages",
    ]
    assert all(t._get_backend() is fake for t in tools)  # type: ignore[attr-defined]
    assert all(t.handle_errors and t.handle_tool_error for t in tools)  # type: ignore[attr-defined]
    assert tools[3].voice == "konan"  # type: ignore[attr-defined]
    text_only = IvoireToolkit(lang="baoule", backend="fake", include_speech=False)
    assert text_only.lang == "bci"
    assert [t.name for t in text_only.get_tools()] == ["ivoire_translate"]
    assert text_only.get_backend() is text_only.get_backend()


def test_toolkit_passes_the_register_and_translator() -> None:
    kit = IvoireToolkit(backend="fake", style="formal", translate_model="mini")
    tr = kit.get_tools()[0]
    assert (tr.style, tr.model) == ("formal", "mini")  # type: ignore[attr-defined]


def test_get_tools_keeps_its_old_shape(fake: FakeBackend) -> None:
    tools = get_tools("bci", fake)
    assert [t.name for t in tools] == ["ivoire_translate", "ivoire_transcribe", "ivoire_speak"]
    assert not any(t.handle_errors for t in tools)  # type: ignore[attr-defined]
    assert [t.name for t in get_tools(backend=fake, include_speech=False)] == ["ivoire_translate"]
    more = get_tools(backend=fake, phrasebook=str(BOOK), handle_errors=True)
    assert more[1].name == "ivoire_phrasebook" and more[0].handle_errors  # type: ignore[attr-defined]


def test_toolkit_tools_run_inside_an_agent(fake: FakeBackend) -> None:
    call = {
        "name": "ivoire_translate",
        "id": "c1",
        "args": {"text": "Venez manger.", "source_lang": "fra", "target_lang": "bci"},
    }
    model = ToolCallingFake(
        messages=iter([AIMessage("", tool_calls=[call]), AIMessage("Bla di like.")])
    )
    agent = create_agent(model, tools=IvoireToolkit(backend=fake).get_tools())
    out = agent.invoke({"messages": [HumanMessage("Dis « venez manger » en baoulé.")]})
    tool_msg = next(m for m in out["messages"] if isinstance(m, ToolMessage))
    assert tool_msg.content == "Bla di like." and out["messages"][-1].content == "Bla di like."


# ---- the translating retriever ------------------------------------------------------------------
class Shelf(BaseRetriever):
    """A French index: returns its documents and records the question."""

    docs: list[Document]
    asked: list[str]

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        self.asked.append(query)
        return list(self.docs)


def _shelf() -> Shelf:
    return Shelf(docs=[Document("Venez manger.", metadata={"page": 3}, id="d1")], asked=[])


async def test_retriever_translates_the_question(fake: FakeBackend) -> None:
    shelf = _shelf()
    retriever = IvoireTranslatingRetriever(retriever=shelf, backend=fake)
    docs = retriever.invoke("Bla di like.")
    assert shelf.asked == ["Venez manger."]
    assert docs[0].page_content == "Venez manger." and docs[0].id == "d1"
    assert docs[0].metadata == {
        "page": 3,
        "ivoire": {"query": "Venez manger.", "query_lang": "fra"},
    }
    assert (await retriever.ainvoke("Bla di like."))[0].metadata == docs[0].metadata
    assert retriever.invoke("   ") == [] and len(shelf.asked) == 2


async def test_retriever_can_translate_the_passages_back(fake: FakeBackend) -> None:
    retriever = IvoireTranslatingRetriever(
        retriever=_shelf(), translator=IvoireTranslator(backend=fake), translate_documents=True
    )
    for docs in (retriever.invoke("Bla di like."), await retriever.ainvoke("Bla di like.")):
        assert docs[0].page_content == "Bla di like."
        assert docs[0].metadata["ivoire"] == {
            "query": "Venez manger.",
            "query_lang": "fra",
            "original": "Venez manger.",
            "original_lang": "fra",
            "lang": "bci",
        }


def test_retriever_checks_its_languages(fake: FakeBackend) -> None:
    with pytest.raises(ValueError, match="index_language"):
        IvoireTranslatingRetriever(retriever=_shelf(), backend=fake, index_language="bci")
    eng = IvoireTranslatingRetriever(retriever=_shelf(), backend=fake, index_language="english")
    assert eng.index_language == "eng"


# ---- create_ivoire_agent ------------------------------------------------------------------------
def test_create_ivoire_agent_answers_in_baoule(fake: FakeBackend) -> None:
    model = ToolCallingFake(messages=iter([AIMessage("Je vais bien, merci.")]))
    agent = create_ivoire_agent(model, backend=fake)
    out = agent.invoke({"messages": [HumanMessage("N tɛ, an ti sɛn?")]})
    last = out["messages"][-1]
    assert last.content == "N liɛ yo'a kpa, n yo."
    assert last.additional_kwargs["ivoire"]["fra"] == "Je vais bien, merci."
    sent = [m for m in model.seen[0] if isinstance(m, HumanMessage)]
    assert sent[-1].content == "Bonjour, comment allez-vous ?"


def test_create_ivoire_agent_takes_a_ready_translator(fake: FakeBackend) -> None:
    model = ToolCallingFake(messages=iter([AIMessage("Je vais bien, merci.")]))
    agent = create_ivoire_agent(
        model, tools=[], translator=IvoireTranslator(backend=fake), max_sentences=None
    )
    out = agent.invoke({"messages": [HumanMessage("N tɛ, an ti sɛn?")]})
    assert out["messages"][-1].content == "N liɛ yo'a kpa, n yo."
