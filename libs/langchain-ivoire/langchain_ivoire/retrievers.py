"""Cross-language retrieval: ask in an Ivorian language, search an index written in French."""

from __future__ import annotations

from typing import Any

from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field

from langchain_ivoire._base import make_backend
from langchain_ivoire._languages import resolve_language, resolve_text_language
from langchain_ivoire._pivot import IVOIRE_KEY
from langchain_ivoire.translator import IvoireTranslator

__all__ = ["IvoireTranslatingRetriever"]


class IvoireTranslatingRetriever(BaseRetriever):
    """Wrap any retriever so it can be asked in Baoulé.

    The question is translated to the language of the index (French by default), the wrapped
    retriever searches as usual, and the passages can be translated back. It needs only the
    translation service, so it works with any existing French index and embedding model.

    Example:
        .. code-block:: python

            from langchain_ivoire import IvoireTranslatingRetriever

            retriever = IvoireTranslatingRetriever(retriever=french_store.as_retriever())
            docs = retriever.invoke("Awe kuun min.")
            docs[0].metadata["ivoire"]["query"]      # the French the index was searched with

    Args:
        retriever: the retriever to wrap (its index is written in ``index_language``).
        lang: the language of the questions (``"bci"``).
        index_language: the language of the indexed documents (``"fra"`` or ``"eng"``).
        style: translation register.
        translate_documents: also translate each passage into ``lang``; the original text is
            kept in ``metadata["ivoire"]["original"]``.
        translator: a ready :class:`~langchain_ivoire.IvoireTranslator` (overrides the backend
            options).
        backend: translation backend (default: the remote API).
        api_key: See ``backend``.
        base_url: See ``backend``.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    retriever: BaseRetriever
    lang: str = "bci"
    index_language: str = "fra"
    style: str = "everyday"
    translate_documents: bool = False
    translator: IvoireTranslator | None = Field(default=None, exclude=True)
    backend: Any = Field(default=None, exclude=True)
    api_key: str | None = Field(default=None, exclude=True, repr=False)
    base_url: str | None = None

    def model_post_init(self, __context: Any) -> None:
        self.lang = resolve_language(self.lang).code
        self.index_language = resolve_text_language(self.index_language)
        if self.index_language == self.lang:
            raise ValueError("index_language must differ from lang")
        if self.translator is None:
            self.translator = IvoireTranslator(
                self.lang,
                style=self.style,
                backend=make_backend(self.backend, self.api_key, self.base_url),
            )
        elif self.translator.lang != self.lang:
            raise ValueError(f"translator is for {self.translator.lang!r}, not {self.lang!r}")

    @property
    def _mt(self) -> IvoireTranslator:
        assert self.translator is not None
        return self.translator

    def _tag(self, docs: list[Document], query: str, texts: list[str] | None) -> list[Document]:
        out = []
        for i, d in enumerate(docs):
            info: dict[str, Any] = {"query": query, "query_lang": self.index_language}
            content = d.page_content
            if texts is not None:
                info.update(original=content, original_lang=self.index_language, lang=self.lang)
                content = texts[i]
            out.append(
                Document(page_content=content, metadata={**d.metadata, IVOIRE_KEY: info}, id=d.id)
            )
        return out

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        if not query.strip():
            return []
        q = self._mt.translate_texts(
            [query], source=self.lang, target=self.index_language, style=self.style
        )[0].text
        docs = self.retriever.invoke(q, {"callbacks": run_manager.get_child()})
        texts = None
        if self.translate_documents and docs:
            back = self._mt.translate_texts(
                [d.page_content for d in docs],
                source=self.index_language,
                target=self.lang,
                style=self.style,
            )
            texts = [t.text for t in back]
        return self._tag(docs, q, texts)

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[Document]:
        if not query.strip():
            return []
        found = await self._mt.atranslate_texts(
            [query], source=self.lang, target=self.index_language, style=self.style
        )
        q = found[0].text
        docs = await self.retriever.ainvoke(q, {"callbacks": run_manager.get_child()})
        texts = None
        if self.translate_documents and docs:
            back = await self._mt.atranslate_texts(
                [d.page_content for d in docs],
                source=self.index_language,
                target=self.lang,
                style=self.style,
            )
            texts = [t.text for t in back]
        return self._tag(docs, q, texts)
