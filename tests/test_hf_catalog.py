"""Hugging Face catalog: normalisation, input parsing, caching and error handling (network mocked)."""
from __future__ import annotations

import time
from unittest.mock import patch

import pytest
import requests

from vinodeck import hf_catalog
from vinodeck.hf_catalog import (CatalogError, CatalogModel, fetch_catalog, fetch_model_details,
                                  model_supports_pull, normalize_model, normalize_repo_input,
                                  read_cached_catalog)


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text
        self.ok = 200 <= status_code < 400

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


RAW_MODELS = [
    {"id": "OpenVINO/Qwen3-0.6B-int4-ov", "author": "OpenVINO", "pipeline_tag": "text-generation",
     "tags": ["openvino", "int4"], "downloads": 1234, "likes": 56, "lastModified": "2026-01-01T00:00:00Z"},
    {"id": "OpenVINO/Qwen3-Embedding-0.6B-int8-ov", "pipeline_tag": "feature-extraction",
     "downloads": 100, "likes": 5},
    {"id": "OpenVINO/whisper-tiny-int8-ov", "pipeline_tag": "automatic-speech-recognition"},
    {"id": "OpenVINO/not-a-model", "pipeline_tag": "image-classification"},
    {"id": "OpenVINO/Qwen3-0.6B-int4-ov", "pipeline_tag": "text-generation"},  # duplicate id
    {"id": "", "pipeline_tag": "text-generation"},  # invalid
    "garbage",
]


class TestNormalize:
    def test_normalize_model(self):
        m = normalize_model(RAW_MODELS[0], official=True)
        assert m.id == "OpenVINO/Qwen3-0.6B-int4-ov" and m.category == "llm"
        assert m.quant == "INT4" and m.quant_title == "INT4"
        assert m.task == "text_generation" and model_supports_pull(m) is True
        assert m.downloads == 1234 and m.likes == 56 and m.official is True
        assert m.last_modified == "2026-01-01T00:00:00Z"
        assert m.page_url == "https://huggingface.co/OpenVINO/Qwen3-0.6B-int4-ov"
        assert m.category_text == "LLM / Chat"

        emb = normalize_model(RAW_MODELS[1], official=False)
        assert emb.category == "embed" and emb.task == "embeddings" and emb.quant == "INT8"
        assert emb.official is False
        cv = normalize_model(RAW_MODELS[3], official=True)
        assert cv.category == "cv" and cv.task is None and model_supports_pull(cv) is False

    def test_details_are_merged(self):
        details = {"OpenVINO/Qwen3-0.6B-int4-ov": {"size": 455_000_000, "gated": True, "fetched_at": time.time()}}
        m = normalize_model(RAW_MODELS[0], official=True, details=details)
        assert m.size_bytes == 455_000_000 and m.gated is True

    def test_dict_roundtrip(self):
        m = normalize_model(RAW_MODELS[0], official=True)
        assert CatalogModel.from_dict(m.as_dict()) == m
        with pytest.raises(ValueError):
            CatalogModel.from_dict({"name": "x"})

    def test_catalog_capabilities(self):
        raw = {"id": "OpenVINO/Qwen3-8B-DFlash-int4-ov", "pipeline_tag": "text-generation",
               "tags": ["openvino", "int4", "reasoning", "tool-calling"]}
        m = normalize_model(raw, official=True)
        assert m.capabilities.reasoning is True and m.capabilities.tools is True
        assert m.capabilities.draft == "dflash" and m.capabilities.mtp is False
        assert m.capabilities.llm is True
        plain = normalize_model({"id": "OpenVINO/whisper-tiny-int8-ov",
                                 "pipeline_tag": "automatic-speech-recognition"}, official=True)
        assert plain.capabilities.has_badges() is False
        vlm = normalize_model({"id": "org/vision-model", "pipeline_tag": "image-text-to-text"}, official=True)
        assert vlm.capabilities.vision is True and vlm.capabilities.llm is True
        # details from the file listing mark MTP and a draft strategy
        details = {"OpenVINO/Qwen3-8B-DFlash-int4-ov": {
            "size": 123, "gated": False, "fetched_at": time.time(),
            "capabilities": {"mtp": True, "draft": "eagle3"},
        }}
        with_caps = normalize_model(raw, official=True, details=details)
        assert with_caps.capabilities.mtp is True and with_caps.capabilities.draft == "eagle3"
        assert with_caps.capabilities.reasoning is True

    @pytest.mark.parametrize("text,expected", [
        ("OpenVINO/Qwen3-0.6B-int4-ov", "OpenVINO/Qwen3-0.6B-int4-ov"),
        ("  https://huggingface.co/OpenVINO/Qwen3-0.6B-int4-ov/  ", "OpenVINO/Qwen3-0.6B-int4-ov"),
        ("huggingface.co/OpenVINO/Qwen3-0.6B-int4-ov?tab=files", "OpenVINO/Qwen3-0.6B-int4-ov"),
        ("openvino/model#readme", "openvino/model"),
        ("just-a-name", ""),
        ("a/b/c", ""),
        ("bad author/name!", ""),
        ("", ""),
        ("/", ""),
    ])
    def test_normalize_repo_input(self, text, expected):
        assert normalize_repo_input(text) == expected


class TestFetchCatalog:
    def test_fetch_official_and_cache(self):
        with patch.object(hf_catalog.requests, "get", return_value=FakeResponse(200, RAW_MODELS)) as get:
            models, from_cache, stamp = fetch_catalog("official")
        assert from_cache is False and stamp
        ids = [m.id for m in models]
        assert ids == ["OpenVINO/Qwen3-0.6B-int4-ov", "OpenVINO/Qwen3-Embedding-0.6B-int8-ov",
                       "OpenVINO/whisper-tiny-int8-ov", "OpenVINO/not-a-model"]
        args, kwargs = get.call_args
        assert kwargs["params"]["author"] == "OpenVINO"
        assert len(ids) == len(set(ids))

        cached = read_cached_catalog("official")
        assert cached is not None
        cached_models, age = cached
        assert len(cached_models) == 4 and age < 5
        assert read_cached_catalog("official", ttl=-1) is None
        assert read_cached_catalog("community") is None

    def test_community_filters_openvino_org(self):
        raw = [{"id": "OpenVINO/x", "pipeline_tag": "text-generation"},
               {"id": "someone/community-model", "pipeline_tag": "text-generation"}]
        with patch.object(hf_catalog.requests, "get", return_value=FakeResponse(200, raw)) as get:
            models, from_cache, _ = fetch_catalog("community")
        assert [m.id for m in models] == ["someone/community-model"]
        assert all(m.official is False for m in models)
        assert get.call_args.kwargs["params"]["filter"] == "openvino"

    def test_rate_limit_uses_stale_cache_or_raises(self):
        with patch.object(hf_catalog.requests, "get", return_value=FakeResponse(200, RAW_MODELS)):
            fetch_catalog("official")
        # expire the cache, then fail the network call
        cache = hf_catalog.load_catalog_cache()
        cache["official"]["fetched_at"] = time.time() - 10 * 24 * 3600
        hf_catalog._atomic_write(hf_catalog.catalog_cache_file(), cache)
        with patch.object(hf_catalog.requests, "get", return_value=FakeResponse(429, text="slow down")):
            models, from_cache, _ = fetch_catalog("official")
        assert from_cache is True and len(models) == 4

        hf_catalog.catalog_cache_file().unlink()
        with patch.object(hf_catalog.requests, "get", return_value=FakeResponse(429, text="slow down")):
            with pytest.raises(CatalogError) as exc:
                fetch_catalog("official")
        assert "лимит" in str(exc.value).lower() or "rate limit" in str(exc.value).lower()

    def test_http_error_and_bad_payload(self):
        for response in (FakeResponse(500, text="boom"), FakeResponse(200, {"not": "a list"}),
                         FakeResponse(200, ValueError("bad json")), FakeResponse(200, [])):
            with patch.object(hf_catalog.requests, "get", return_value=response):
                with pytest.raises(CatalogError):
                    fetch_catalog("official")

    def test_network_exception(self):
        with patch.object(hf_catalog.requests, "get", side_effect=requests.ConnectionError("offline")):
            with pytest.raises(CatalogError):
                fetch_catalog("official")


class TestModelDetails:
    def test_details_size_and_cache(self):
        payload = {"siblings": [{"size": 100}, {"size": 200}, {"size": None}, {"size": "x"}]}
        with patch.object(hf_catalog.requests, "get", return_value=FakeResponse(200, payload)) as get:
            details = fetch_model_details("OpenVINO/demo")
        assert details == {"size": 300, "gated": False, "capabilities": {}}
        assert get.call_args.kwargs["params"] == {"blobs": "true"}
        with patch.object(hf_catalog.requests, "get", side_effect=AssertionError("must use cache")):
            assert fetch_model_details("OpenVINO/demo") == {"size": 300, "gated": False, "capabilities": {}}
        with patch.object(hf_catalog.requests, "get", return_value=FakeResponse(200, payload)):
            assert fetch_model_details("OpenVINO/demo", use_cache=False)["size"] == 300

    def test_details_capabilities_from_siblings(self):
        payload = {"siblings": [
            {"rfilename": "openvino_model.xml", "size": 1000},
            {"rfilename": "openvino_model.bin", "size": 2000},
            {"rfilename": "openvino_mtp_model.xml", "size": 500},
            {"rfilename": "config.json", "size": 10},
        ]}
        with patch.object(hf_catalog.requests, "get", return_value=FakeResponse(200, payload)):
            details = fetch_model_details("OpenVINO/mtp-model", use_cache=False)
        assert details == {"size": 3510, "gated": False, "capabilities": {"mtp": True}}
        assert hf_catalog.cached_detail("OpenVINO/mtp-model")["capabilities"] == {"mtp": True}
        raw = [{"id": "OpenVINO/mtp-model", "pipeline_tag": "text-generation"}]
        with patch.object(hf_catalog.requests, "get", return_value=FakeResponse(200, raw)):
            fetch_catalog("official")
        models, _age = read_cached_catalog("official")
        assert models[0].size_bytes == 3510 and models[0].capabilities.mtp is True
        # A repository without MTP/draft files stores an empty dict: "inspected, nothing found".
        with patch.object(hf_catalog.requests, "get", return_value=FakeResponse(200, {"siblings": []})):
            assert fetch_model_details("org/plain", use_cache=False) == {
                "size": None, "gated": False, "capabilities": {}}
        assert hf_catalog.cached_detail("org/plain")["capabilities"] == {}
        # Entries written before capability detection have no capabilities key and are reported as unknown.
        hf_catalog.save_detail("org/legacy", 123)
        assert hf_catalog.detail_capabilities(hf_catalog.cached_detail("org/legacy")) is None
        assert hf_catalog.detail_capabilities(hf_catalog.cached_detail("org/plain")) == {}

    def test_gated_and_missing(self):
        with patch.object(hf_catalog.requests, "get", return_value=FakeResponse(403)):
            assert fetch_model_details("org/gated") == {"size": None, "gated": True, "capabilities": {}}
        assert hf_catalog.cached_detail("org/gated")["gated"] is True
        with patch.object(hf_catalog.requests, "get", return_value=FakeResponse(404)):
            with pytest.raises(CatalogError):
                fetch_model_details("org/missing")
        with patch.object(hf_catalog.requests, "get", return_value=FakeResponse(500)):
            with pytest.raises(CatalogError):
                fetch_model_details("org/error")
        with patch.object(hf_catalog.requests, "get", side_effect=requests.Timeout("slow")):
            with pytest.raises(CatalogError):
                fetch_model_details("org/timeout")
