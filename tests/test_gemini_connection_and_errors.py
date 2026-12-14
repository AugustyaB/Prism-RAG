"""Tests for GeminiGenerator REST transport, CA fallback, thinking-part extraction, and strict error handling."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import requests
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import src.api.server as srv
import src.auth.security as sec
import src.database.relational as rel
import src.jobs.ingestion_worker as ing
from src.agents.memory import ConversationMemoryManager
from src.config import settings
from src.database.semantic_cache import reset_semantic_cache
from src.generation.generator import GeminiGenerator, GeminiProviderError


def test_gemini_generator_uses_header_key_and_filters_thought_parts():
    """Verify GeminiGenerator uses x-goog-api-key header (never URL query param) and ignores thought parts."""
    mock_resp = MagicMock(spec=requests.Response)
    mock_resp.ok = True
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "internal thought process...", "thought": True},
                        {"text": "Grounded answer using quorum formula [tech_manual.pdf, p. 1]."},
                    ]
                }
            }
        ]
    }

    with patch("src.generation.generator.requests.post", return_value=mock_resp) as mock_post:
        gen = GeminiGenerator(api_key="AIzaSyUnitTestSecret123")
        ans = gen.generate("Explain quorum", "--- Document: tech_manual.pdf (Page: 1) ---\nQuorum = N/2 + 1.")

    from src.config import Settings

    assert Settings.model_fields["gemini_model"].default == "gemini-3.5-flash"
    assert ans == "Grounded answer using quorum formula [tech_manual.pdf, p. 1]."
    call_args, call_kwargs = mock_post.call_args
    assert f"/{settings.gemini_model}:generateContent" in call_args[0]
    assert "key=" not in call_args[0], "API key must NOT appear in request URL logs"
    assert call_kwargs["headers"]["x-goog-api-key"] == "AIzaSyUnitTestSecret123"


def test_gemini_generator_quota_429_vs_auth_error_403():
    """HTTP 429 returns fallback trigger string; HTTP 403/400 raises explicit GeminiProviderError."""
    quota_resp = MagicMock(spec=requests.Response)
    quota_resp.ok = False
    quota_resp.status_code = 429
    quota_resp.json.return_value = {"error": {"status": "RESOURCE_EXHAUSTED", "message": "Quota reached"}}

    with patch("src.generation.generator.requests.post", return_value=quota_resp):
        gen = GeminiGenerator(api_key="AIzaSyUnitTestSecret123")
        out = gen.generate("Test", "Context")
    assert out.startswith("Error querying Gemini API: 429")

    bad_key_resp = MagicMock(spec=requests.Response)
    bad_key_resp.ok = False
    bad_key_resp.status_code = 403
    bad_key_resp.json.return_value = {"error": {"status": "PERMISSION_DENIED", "message": "API key restricted"}}

    with patch("src.generation.generator.requests.post", return_value=bad_key_resp):
        gen = GeminiGenerator(api_key="AIzaSyBadKey")
        with pytest.raises(GeminiProviderError) as exc_info:
            gen.generate("Test", "Context")
    assert exc_info.value.status_code == 403
    assert "PERMISSION_DENIED" in str(exc_info.value)


def test_gemini_generator_ssl_retry_with_windows_ca_bundle(monkeypatch):
    """If standard SSL fails with SSLError on Windows, retries once cleanly with Windows CA bundle."""
    ok_resp = MagicMock(spec=requests.Response)
    ok_resp.ok = True
    ok_resp.status_code = 200
    ok_resp.json.return_value = {"candidates": [{"content": {"parts": [{"text": "TLS recovered"}]}}]}

    monkeypatch.setattr("src.generation.generator._build_windows_ca_bundle", lambda: "C:/fake/win_ca.pem")
    with patch(
        "src.generation.generator.requests.post",
        side_effect=[requests.exceptions.SSLError("cert verify failed"), ok_resp],
    ) as mock_post:
        gen = GeminiGenerator(api_key="AIzaSySslRetryTest")
        ans = gen.generate("Ping", "Context")

    assert ans == "TLS recovered"
    assert mock_post.call_count == 2
    assert mock_post.call_args_list[1].kwargs["verify"] == "C:/fake/win_ca.pem"


def test_gemini_generator_stream_extracts_sse_tokens_cleanly():
    """Verify GeminiGenerator.stream_generate parses SSE chunks excluding thought parts."""
    sse_lines = [
        b'data: {"candidates":[{"content":{"parts":[{"text":"thinking...","thought":true}]}}]}',
        b'data: {"candidates":[{"content":{"parts":[{"text":"Strict majority "}]}}]}',
        b'data: {"candidates":[{"content":{"parts":[{"text":"prevents split-brain."}]}}]}',
    ]
    stream_ctx = MagicMock()
    stream_ctx.ok = True
    stream_ctx.iter_lines.return_value = sse_lines
    stream_ctx.__enter__.return_value = stream_ctx
    stream_ctx.__exit__.return_value = False

    with patch("src.generation.generator.requests.post", return_value=stream_ctx):
        gen = GeminiGenerator(api_key="AIzaSyStreamTest")
        tokens = list(gen.stream_generate("Explain quorum", "Context", raise_on_error=True))

    assert tokens == ["Strict majority ", "prevents split-brain."]


def test_server_surfaces_gemini_provider_error_instead_of_heuristics(tmp_path):
    """Explicit Gemini HTTP 400/403 key error must surface directly, NOT fall back silently to heuristics."""
    db_path = tmp_path / "gemini_err_test.db"
    test_db_url = f"sqlite:///{db_path}"

    orig_url = settings.database_url
    orig_auth = settings.auth_enabled
    orig_engine = rel.engine
    orig_session = rel.SessionLocal
    orig_ret = srv.retriever
    orig_vs = srv.vector_store
    orig_emb = srv.embedder
    orig_ing = srv.ingestion_pipeline
    orig_job = srv.job_manager
    orig_mem = srv.memory_manager
    orig_pipe = srv.agentic_pipeline

    test_engine = create_engine(test_db_url, connect_args={"check_same_thread": False})
    test_session_maker = sessionmaker(bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False)

    fake_emb = SimpleNamespace(embed_query=lambda q: [1.0, 0.0, 0.0, 0.0])
    fake_ret = SimpleNamespace(
        embedder=fake_emb,
        retrieve=lambda q, **kw: {
            "context": "--- Document: compliance_policy.pdf (Page: 1) ---\nAES-256 required.",
            "results": [{"text": "AES-256 required.", "parent_id": "p1", "score": 0.9, "metadata": {"source_pdf": "compliance_policy.pdf", "page_number": 1}}],
            "abstained": False,
            "abstention_reason": None,
            "top_score": 0.9,
            "mode": "hybrid_rerank",
            "multi_query": {"decomposed": False},
            "crag": {"grade": "high", "action": "proceed"},
        },
    )
    try:
        settings.database_url = test_db_url
        settings.auth_enabled = False
        rel.engine = test_engine
        rel.SessionLocal = test_session_maker
        srv.SessionLocal = test_session_maker
        srv.db_session_factory = test_session_maker
        sec.SessionLocal = test_session_maker
        ing.SessionLocal = test_session_maker
        rel.init_db()
        sec.seed_demo_accounts()
        reset_semantic_cache()

        srv.retriever = fake_ret
        srv.embedder = fake_emb
        srv.vector_store = SimpleNamespace(embedder=fake_emb)
        srv.ingestion_pipeline = SimpleNamespace()
        srv.job_manager = SimpleNamespace()
        srv.memory_manager = ConversationMemoryManager(session_factory=test_session_maker)
        srv.agentic_pipeline = SimpleNamespace()

        bad_resp = MagicMock(spec=requests.Response)
        bad_resp.ok = False
        bad_resp.status_code = 400
        bad_resp.json.return_value = {"error": {"status": "INVALID_ARGUMENT", "message": "API key not valid"}}

        client = TestClient(srv.app)
        with patch("src.generation.generator.requests.post", return_value=bad_resp):
            r = client.post(
                "/api/query",
                json={"query": "Encryption standard?", "provider": "gemini", "api_key": "AIzaSyBad"},
            )
            assert r.status_code == 400
            assert "API key not valid" in r.json()["detail"]

            with client.stream(
                "POST",
                "/api/query/stream",
                json={"query": "Stream bad key check", "provider": "gemini", "api_key": "AIzaSyBad"},
            ) as sr:
                assert sr.status_code == 200
                body = sr.read().decode("utf-8")
                assert "API key not valid" in body
                assert '"done": true' in body
    finally:
        reset_semantic_cache()
        test_engine.dispose()
        settings.database_url = orig_url
        settings.auth_enabled = orig_auth
        rel.engine = orig_engine
        rel.SessionLocal = orig_session
        srv.SessionLocal = orig_session
        srv.db_session_factory = orig_session
        sec.SessionLocal = orig_session
        ing.SessionLocal = orig_session
        srv.retriever = orig_ret
        srv.vector_store = orig_vs
        srv.embedder = orig_emb
        srv.ingestion_pipeline = orig_ing
        srv.job_manager = orig_job
        srv.memory_manager = orig_mem
        srv.agentic_pipeline = orig_pipe
