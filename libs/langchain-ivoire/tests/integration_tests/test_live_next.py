"""Live checks of the streaming, fast-translator and one-request speech paths.

Skipped unless both variables are set (nothing is hard-coded, and the key is never printed):

    IVOIRE_TEST_BASE_URL   the server to test, e.g. https://api.abyshire.ci
    IVOIRE_TEST_API_KEY    a key for it

Run with ``pytest tests/integration_tests/test_live_next.py -m integration``. The whole module
makes seven light requests.
"""

from __future__ import annotations

import os

import pytest

from langchain_ivoire import (
    CachedBackend,
    IvoireSpeaker,
    IvoireToolkit,
    IvoireTranslator,
    RemoteBackend,
)
from langchain_ivoire.audio import chunks_to_speech

pytestmark = pytest.mark.integration

BASE_URL = os.environ.get("IVOIRE_TEST_BASE_URL", "")
API_KEY = os.environ.get("IVOIRE_TEST_API_KEY", "")


@pytest.fixture(scope="module")
def backend() -> RemoteBackend:
    if not (BASE_URL and API_KEY):
        pytest.skip("set IVOIRE_TEST_BASE_URL and IVOIRE_TEST_API_KEY to run the live tests")
    return RemoteBackend(base_url=BASE_URL, api_key=API_KEY, timeout=120)


def test_fast_translator(backend: RemoteBackend) -> None:
    r = IvoireTranslator(source="fra", target="bci", backend=backend, model="mini").invoke(
        "Venez manger."
    )
    assert r.text and r.metadata["model"]["tier"] == "fast"


def test_batch_is_one_request_and_reports_the_quota(backend: RemoteBackend) -> None:
    before = backend.usage.get("requests", 0)
    out = IvoireTranslator(source="fra", target="bci", backend=backend).batch(
        ["Bonjour.", "Merci.", "Venez manger."]
    )
    assert len(out) == 3 and all(o.text for o in out)
    assert backend.usage["requests"] == before + 1
    quota = backend.rate_limit  # only behind the gateway
    if quota is not None and quota.limit is not None and quota.remaining is not None:
        assert quota.limit >= quota.remaining >= 0


def test_speech_in_one_request(backend: RemoteBackend) -> None:
    before = backend.usage.get("requests", 0)
    s = IvoireSpeaker(backend=backend).invoke("Bla di like.")
    assert s.audio[:4] == b"RIFF" and backend.usage["requests"] == before + 1


def test_speech_stream(backend: RemoteBackend) -> None:
    chunks = list(IvoireSpeaker(backend=backend).stream_speech("Bla di like."))
    speech = chunks_to_speech(chunks, text="Bla di like.")
    assert chunks[0].sample_rate == 24000 and speech.audio_s and 0.3 < speech.audio_s < 10


def test_mp3(backend: RemoteBackend) -> None:
    s = IvoireSpeaker(backend=backend, response_format="mp3").invoke("Bla di like.")
    assert s.media_type == "audio/mpeg" and len(s.audio) > 500


def test_cache_and_toolkit(backend: RemoteBackend) -> None:
    cached = CachedBackend(backend)
    translate = IvoireToolkit(backend=cached, include_speech=False).get_tools()[0]
    args = {"text": "Merci beaucoup.", "source_lang": "fra", "target_lang": "bci"}
    assert translate.invoke(args) == translate.invoke(args)
    assert cached.stats["hits"] == 1 and cached.stats["misses"] == 1
