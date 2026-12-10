"""Text translation between an Ivorian language, French and English (English pivots via French)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Union, cast

from langchain_core.runnables import Runnable, RunnableConfig

from langchain_ivoire._base import BackendComponent
from langchain_ivoire._languages import resolve_text_language
from langchain_ivoire.backends import STYLES, BackendLike
from langchain_ivoire.types import Transcription, Translation

__all__ = ["IvoireTranslator", "TranslatorInput"]

TranslatorInput = Union[str, Transcription, Translation, "dict[str, Any]"]
"""Text, a :class:`Transcription`/:class:`Translation` (its ``.text``), or
``{"text": ..., "source"?: ..., "target"?: ..., "style"?: ...}``."""


def _check_style(style: str) -> str:
    if style not in STYLES:
        raise ValueError(f"unknown style {style!r}; choose one of {', '.join(STYLES)}")
    return style


class IvoireTranslator(BackendComponent, Runnable[TranslatorInput, Translation]):
    """Translate between ``lang`` and French/English.

    Example:
        .. code-block:: python

            from langchain_ivoire import IvoireTranslator

            to_fr = IvoireTranslator(lang="bci")                       # bci -> fra
            to_bci = IvoireTranslator(lang="bci", source="eng", target="bci")
            to_fr.invoke("Bla di like.").text   # 'Venez manger.'
            to_fr.batch(["Bla di like.", "N tɛ."])   # one request for up to 32 texts

            fast = IvoireTranslator(lang="bci", source="fra", target="bci", model="mini")

    Args:
        lang: the Ivorian language (``"bci"``).
        source: direction; default ``lang`` -> ``"fra"``. Codes: ``lang``, ``"fra"``, ``"eng"``.
        target: See ``source``.
        style: ``"everyday"`` (default), ``"tale"`` (story register) or ``"formal"``.
        model: which translator to use, for backends that serve several: ``None`` (the backend's
            own choice), ``"mini"`` (the remote API's fast translator: Baoulé and French only,
            lower latency and cost; English directions use the default translator) or a model id.
        backend: see :class:`~langchain_ivoire.IvoireTranscriber`.
        api_key: See ``backend``.
        base_url: See ``backend``.
    """

    def __init__(
        self,
        lang: str = "bci",
        *,
        source: str | None = None,
        target: str | None = None,
        style: str = "everyday",
        backend: BackendLike = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        self._setup(lang, backend, api_key, base_url)
        if model is not None and (not isinstance(model, str) or not model.strip()):
            raise ValueError("model must be a non-empty string or None")
        self.model = model.strip() if model is not None else None
        self.source = resolve_text_language(source or self.lang)
        self.target = resolve_text_language(
            target or ("fra" if self.source != "fra" else self.lang)
        )
        if self.source == self.target:
            raise ValueError(f"source and target are both {self.source!r}")
        self.style = _check_style(style)
        self.name = "ivoire_translator"

    def __repr__(self) -> str:
        return (
            f"IvoireTranslator(lang={self.lang!r}, source={self.source!r}, target={self.target!r}, "
            f"style={self.style!r}, "
            + (f"model={self.model!r}, " if self.model else "")
            + f"backend={self.backend!r})"
        )

    def _parse(self, input: TranslatorInput) -> tuple[str, str, str, str]:
        if isinstance(input, str):
            return input, self.source, self.target, self.style
        if isinstance(input, (Transcription, Translation)):
            src = input.lang if isinstance(input, Transcription) else input.target
            return input.text, resolve_text_language(src), self.target, self.style
        if isinstance(input, dict):
            if "text" not in input:
                raise ValueError("dict input needs a 'text' key")
            return (
                str(input["text"]),
                resolve_text_language(input.get("source") or self.source),
                resolve_text_language(input.get("target") or self.target),
                _check_style(input.get("style") or self.style),
            )
        raise TypeError(f"unsupported translator input: {type(input).__name__}")

    def _model_kw(self) -> dict[str, Any]:
        # only when chosen: backends written before translator models existed keep working
        return {"model": self.model} if self.model is not None else {}

    # ---- batch helpers used by with_language / the voice agent -------------------------------
    def translate_texts(
        self,
        texts: Sequence[str],
        *,
        source: str | None = None,
        target: str | None = None,
        style: str | None = None,
    ) -> list[Translation]:
        """Translate several texts in one backend call (no callbacks)."""
        return self.backend.translate(
            list(texts),
            source=resolve_text_language(source or self.source),
            target=resolve_text_language(target or self.target),
            style=_check_style(style or self.style),
            **self._model_kw(),
        )

    async def atranslate_texts(
        self,
        texts: Sequence[str],
        *,
        source: str | None = None,
        target: str | None = None,
        style: str | None = None,
    ) -> list[Translation]:
        return await self.backend.atranslate(
            list(texts),
            source=resolve_text_language(source or self.source),
            target=resolve_text_language(target or self.target),
            style=_check_style(style or self.style),
            **self._model_kw(),
        )

    # ---- Runnable ----------------------------------------------------------------------------
    def _translate(self, input: TranslatorInput) -> Translation:
        text, src, tgt, style = self._parse(input)
        if not text.strip():
            return Translation(text="", source=src, target=tgt, source_text=text, style=style)
        return self.backend.translate(
            [text], source=src, target=tgt, style=style, **self._model_kw()
        )[0]

    async def _atranslate(self, input: TranslatorInput) -> Translation:
        text, src, tgt, style = self._parse(input)
        if not text.strip():
            return Translation(text="", source=src, target=tgt, source_text=text, style=style)
        out = await self.backend.atranslate(
            [text], source=src, target=tgt, style=style, **self._model_kw()
        )
        return out[0]

    def invoke(
        self, input: TranslatorInput, config: RunnableConfig | None = None, **kwargs: Any
    ) -> Translation:
        return self._call_with_config(self._translate, input, config)

    async def ainvoke(
        self, input: TranslatorInput, config: RunnableConfig | None = None, **kwargs: Any
    ) -> Translation:
        return await self._acall_with_config(self._atranslate, input, config)

    # ---- batch: one backend call per direction instead of one per text -----------------------
    def _groups(
        self, inputs: list[TranslatorInput]
    ) -> tuple[
        list[Translation | Exception | None], dict[tuple[str, str, str], list[int]], list[str]
    ]:
        """Parse every input; empty texts and bad inputs are settled here, the rest grouped."""
        out: list[Translation | Exception | None] = [None] * len(inputs)
        texts = [""] * len(inputs)
        groups: dict[tuple[str, str, str], list[int]] = {}
        for i, item in enumerate(inputs):
            try:
                text, src, tgt, style = self._parse(item)
            except Exception as e:
                out[i] = e
                continue
            if not text.strip():
                out[i] = Translation(text="", source=src, target=tgt, source_text=text, style=style)
                continue
            texts[i] = text
            groups.setdefault((src, tgt, style), []).append(i)
        return out, groups, texts

    def _translate_many(self, inputs: list[TranslatorInput]) -> list[Translation | Exception]:
        out, groups, texts = self._groups(inputs)
        for (src, tgt, style), idx in groups.items():
            try:
                res: Sequence[Translation | Exception] = self.backend.translate(
                    [texts[i] for i in idx], source=src, target=tgt, style=style, **self._model_kw()
                )
            except Exception as e:
                res = [e] * len(idx)
            for i, r in zip(idx, res, strict=True):
                out[i] = r
        return cast("list[Translation | Exception]", out)

    async def _atranslate_many(
        self, inputs: list[TranslatorInput]
    ) -> list[Translation | Exception]:
        out, groups, texts = self._groups(inputs)
        for (src, tgt, style), idx in groups.items():
            try:
                res: Sequence[Translation | Exception] = await self.backend.atranslate(
                    [texts[i] for i in idx], source=src, target=tgt, style=style, **self._model_kw()
                )
            except Exception as e:
                res = [e] * len(idx)
            for i, r in zip(idx, res, strict=True):
                out[i] = r
        return cast("list[Translation | Exception]", out)

    def batch(
        self,
        inputs: Sequence[TranslatorInput],
        config: RunnableConfig | list[RunnableConfig] | None = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any,
    ) -> list[Translation]:
        """Translate many inputs with one backend call per direction and style.

        The remote API takes 32 texts per request, so 100 texts are 4 requests instead of 100.
        Each input still gets its own traced run; with ``return_exceptions=True`` a failed
        request shows up as the exception of every input it carried.
        """
        return self._batch_with_config(
            self._translate_many, list(inputs), config, return_exceptions=return_exceptions
        )

    async def abatch(
        self,
        inputs: Sequence[TranslatorInput],
        config: RunnableConfig | list[RunnableConfig] | None = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any,
    ) -> list[Translation]:
        return await self._abatch_with_config(
            self._atranslate_many, list(inputs), config, return_exceptions=return_exceptions
        )
