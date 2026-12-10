"""Ask a French knowledge base in Baoulé: ``IvoireTranslatingRetriever``.

The question is translated to French, an ordinary vector store searches its French documents,
and the passage found is translated back. Only the translation service is needed: the index and
its embedding model stay as they are.

Offline (fake backend and its deterministic embeddings; no key, no network)::

    python examples/translating_retriever.py

With the hosted API, pass your own French retriever instead of the in-memory one below and drop
``backend=`` (the key comes from ``IVOIRE_API_KEY``).
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore

from langchain_ivoire import (
    CachedBackend,
    FakeBackend,
    IvoireEmbeddings,
    IvoireTranslatingRetriever,
)

DOCS = [
    "Si vous avez faim, le maquis du marché sert à manger jusqu'à vingt-deux heures.",
    "Le dispensaire est fermé le dimanche.",
    "L'école reprend le lundi après les congés.",
]
QUESTION = "Awe kuun min."  # "I am very hungry."


def main() -> list[Document]:
    # the fake backend knows one sentence; what it cannot translate comes back marked "[fra>bci]"
    backend = CachedBackend(
        FakeBackend(translations={("bci", "fra", QUESTION): "J'ai faim, où manger ?"})
    )
    # any French retriever works here; this one uses the fake backend's offline vectors
    store = InMemoryVectorStore(IvoireEmbeddings(backend=backend))
    store.add_texts(DOCS)

    retriever = IvoireTranslatingRetriever(
        retriever=store.as_retriever(search_kwargs={"k": 1}),
        backend=backend,
        translate_documents=True,
    )
    docs = retriever.invoke(QUESTION)
    for d in docs:
        info = d.metadata["ivoire"]
        print("searched with:", info["query"])
        print("found        :", info["original"])
        print("in Baoulé    :", d.page_content)
    return docs


if __name__ == "__main__":
    main()
