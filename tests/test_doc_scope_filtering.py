"""Unit, Qdrant Retrieval, Semantic Cache & FastAPI Integration Tests for Document-Scoped Filtering (`file_hashes`)."""

from __future__ import annotations

import hashlib
import json
import math
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import src.api.server as srv
import src.auth.security as sec
import src.database.relational as rel
import src.jobs.ingestion_worker as ing
from src.agents.memory import ConversationMemoryManager
from src.agents.state_machine import AgenticRAGPipeline
from src.config import settings
from src.database.models import User
from src.database.semantic_cache import (
    SemanticQueryCache,
    normalize_scope_key,
    reset_semantic_cache,
)
from src.database.vector_store import VectorStore, build_document_scope_filter, combine_filters
from src.ingestion.chunker import TextChunk
from src.ingestion.classifier import PageType
from src.ingestion.pipeline import IngestionResult
from src.retrieval.retriever import Retriever


class _DeterministicStubEmbedder:
    """Fast hermetic 16-d embedder & lexical reranker for Qdrant filter verification."""

    @staticmethod
    def _vec(text: str) -> list[float]:
        digest = hashlib.sha256(text.strip().lower().encode("utf-8")).digest()
        vals = [float(b) + 1.0 for b in digest[:16]]
        norm = math.sqrt(sum(v * v for v in vals))
        return [v / norm for v in vals]

    def embed_text(self, text: str) -> list[float]:
        return self._vec(text)

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        q_words = {w for w in query.lower().split() if len(w) >= 3}
        scores = []
        for t in texts:
            t_lower = t.lower()
            overlap = sum(1 for w in q_words if w in t_lower)
            scores.append(0.85 if overlap > 0 else -0.5)
        return scores


def test_build_document_scope_filter_and_cache_scope_isolation():
    """Verify build_document_scope_filter normalization and SemanticQueryCache scope isolation."""
    assert build_document_scope_filter(None) is None
    assert build_document_scope_filter([]) is None
    assert build_document_scope_filter(["  ", ""]) is None

    filt = build_document_scope_filter(["hash_b", "hash_a", "hash_b"])
    assert filt is not None and filt.must
    cond = filt.must[0]
    assert cond.key == "file_hash"
    assert cond.match.any == ["hash_a", "hash_b"]

    cache = SemanticQueryCache(max_entries=50, similarity_threshold=0.95)
    emb = [1.0, 0.0, 0.0, 0.0]
    scope_a = normalize_scope_key(["hash_a"])
    scope_b = normalize_scope_key(["hash_b"])
    cache.set(
        "What is the policy?",
        emb,
        {"answer": "Only Doc A answer"},
        org_id="default_org",
        role="ADMIN",
        mode="hybrid_rerank",
        scope_key=scope_a,
    )

    assert cache.get("What is the policy?", emb, org_id="default_org", role="ADMIN", mode="hybrid_rerank", scope_key=scope_a) is not None
    assert cache.get("What is the policy?", emb, org_id="default_org", role="ADMIN", mode="hybrid_rerank", scope_key=scope_b) is None
    assert cache.get("What is the policy?", emb, org_id="default_org", role="ADMIN", mode="hybrid_rerank", scope_key="") is None


def test_qdrant_document_scope_filtering_and_rbac_safety(tmp_path):
    """Verify real Qdrant pre-retrieval file_hash scoping isolates docs and preserves tenant RBAC."""
    orig_vdb_dir = settings.vector_db_dir
    orig_auth = settings.auth_enabled
    settings.vector_db_dir = tmp_path / "scoped_qdrant"
    settings.auth_enabled = True
    vs = None
    try:
        embedder = _DeterministicStubEmbedder()
        vs = VectorStore(embedder=embedder, collection_name="test_scoped_col")
        retriever = Retriever(vector_store=vs)

        doc_a_hash = "hash_doc_alpha_111"
        doc_b_hash = "hash_doc_beta_222"

        res_a = IngestionResult(
            source_pdf="alpha_manual.pdf",
            file_hash=doc_a_hash,
            total_pages=1,
            classification_summary={PageType.TEXT: 1, PageType.IMAGE: 0, PageType.MIXED: 0},
            total_chunks=1,
            chunks=[
                TextChunk(
                    text="Alpha manual specifies turbine voltage 480V threshold.",
                    char_count=55,
                    metadata={
                        "page_number": 1,
                        "org_id": "default_org",
                        "visibility": "ORG",
                        "allowed_roles": ["ADMIN", "MANAGER", "ANALYST", "VIEWER"],
                    },
                )
            ],
        )
        setattr(res_a, "org_id", "default_org")

        res_b = IngestionResult(
            source_pdf="beta_policy.pdf",
            file_hash=doc_b_hash,
            total_pages=1,
            classification_summary={PageType.TEXT: 1, PageType.IMAGE: 0, PageType.MIXED: 0},
            total_chunks=1,
            chunks=[
                TextChunk(
                    text="Beta policy defines audit retention 7 years mandate.",
                    char_count=52,
                    metadata={
                        "page_number": 1,
                        "org_id": "default_org",
                        "visibility": "ORG",
                        "allowed_roles": ["ADMIN", "MANAGER", "ANALYST", "VIEWER"],
                    },
                )
            ],
        )
        setattr(res_b, "org_id", "default_org")

        vs.add_document(res_a)
        vs.add_document(res_b)

        user_default = User(id="u1", email="admin@default.org", org_id="default_org", role="ADMIN")
        user_other = User(id="u2", email="admin@tenant_b.org", org_id="tenant_b", role="ADMIN")

        # 1. Scoped to doc_b ONLY when querying about turbine voltage -> must abstain or avoid doc_a
        scoped_to_b = retriever.retrieve(
            "turbine voltage 480V threshold",
            mode="hybrid_rerank",
            query_filter=build_document_scope_filter([doc_b_hash]),
            user=user_default,
            enable_multi_query=False,
            enable_crag=False,
        )
        assert scoped_to_b["abstained"] is True

        # 2. Scoped to doc_b ONLY when querying audit retention -> retrieves strictly beta_policy.pdf
        scoped_b_hit = retriever.retrieve(
            "audit retention mandate",
            mode="bm25_only",
            query_filter=build_document_scope_filter([doc_b_hash]),
            user=user_default,
            enable_multi_query=False,
            enable_crag=False,
        )
        assert scoped_b_hit["abstained"] is False
        assert len(scoped_b_hit["results"]) == 1
        assert scoped_b_hit["results"][0]["metadata"]["file_hash"] == doc_b_hash

        # 3. Cross-tenant user attempting to filter on default_org doc_a_hash -> RBAC blocks cleanly
        cross_tenant = retriever.retrieve(
            "turbine voltage",
            mode="hybrid_rerank",
            query_filter=build_document_scope_filter([doc_a_hash]),
            user=user_other,
            enable_multi_query=False,
            enable_crag=False,
        )
        assert cross_tenant["abstained"] is True
        assert cross_tenant["abstention_reason"] == "RBAC_EMPTY_RETRIEVAL"

        # 4. AgenticRAGPipeline honors file_hashes filter cleanly
        pipeline = AgenticRAGPipeline(retriever=retriever, vector_store=vs, generator=SimpleNamespace(model_name="stub"))
        pipe_state = pipeline.run(
            "turbine voltage",
            user=user_default,
            mode="bm25_only",
            file_hashes=[doc_b_hash],
        )
        assert pipe_state["abstained"] is True
    finally:
        if vs is not None and getattr(vs, "client", None) is not None:
            try:
                vs.client.close()
            except Exception:
                pass
        settings.vector_db_dir = orig_vdb_dir
        settings.auth_enabled = orig_auth


def test_api_query_and_stream_forward_file_hashes_and_scope_cache(tmp_path):
    """Verify POST /api/query and POST /api/query/stream pass file_hashes filter and isolate cache entries."""
    db_path = tmp_path / "api_scope.db"
    test_db_url = f"sqlite:///{db_path}"

    orig_url = settings.database_url
    orig_auth = settings.auth_enabled
    orig_engine = rel.engine
    orig_session = rel.SessionLocal
    orig_vs = srv.vector_store
    orig_ret = srv.retriever
    orig_emb = srv.embedder
    orig_ing = srv.ingestion_pipeline
    orig_job = srv.job_manager
    orig_mem = srv.memory_manager
    orig_pipe = srv.agentic_pipeline

    test_engine = create_engine(test_db_url, connect_args={"check_same_thread": False})
    test_session_maker = sessionmaker(bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False)

    class _RecordingRetriever:
        def __init__(self) -> None:
            self.embedder = _DeterministicStubEmbedder()
            self.calls: list[Any] = []

        def retrieve(self, query: str, **kwargs: Any) -> dict[str, Any]:
            qf = kwargs.get("query_filter")
            self.calls.append(qf)
            target_hash = None
            if qf is not None and getattr(qf, "must", None):
                for cond in qf.must:
                    if getattr(cond, "key", None) == "file_hash":
                        target_hash = cond.match.any[0]
            if target_hash == "hash_only_b":
                return {
                    "context": "--- Document: b.pdf (Page: 1) ---\nBeta scoped answer.",
                    "results": [
                        {
                            "text": "Beta scoped answer.",
                            "parent_id": "b-p1",
                            "score": 0.91,
                            "metadata": {"source_pdf": "b.pdf", "page_number": 1, "page_end": 1, "file_hash": "hash_only_b"},
                        }
                    ],
                    "abstained": False,
                    "abstention_reason": None,
                    "top_score": 0.91,
                    "mode": "hybrid_rerank",
                    "multi_query": {"decomposed": False},
                    "crag": {"grade": "high", "action": "proceed"},
                }
            return {
                "context": "--- Document: a.pdf (Page: 1) ---\nAlpha global answer.",
                "results": [
                    {
                        "text": "Alpha global answer.",
                        "parent_id": "a-p1",
                        "score": 0.94,
                        "metadata": {"source_pdf": "a.pdf", "page_number": 1, "page_end": 1, "file_hash": "hash_only_a"},
                    }
                ],
                "abstained": False,
                "abstention_reason": None,
                "top_score": 0.94,
                "mode": "hybrid_rerank",
                "multi_query": {"decomposed": False},
                "crag": {"grade": "high", "action": "proceed"},
            }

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

        rec_ret = _RecordingRetriever()
        srv.retriever = rec_ret
        srv.embedder = rec_ret.embedder
        srv.vector_store = SimpleNamespace(embedder=rec_ret.embedder)
        srv.ingestion_pipeline = SimpleNamespace()
        srv.job_manager = SimpleNamespace()
        srv.agentic_pipeline = SimpleNamespace()
        srv.memory_manager = ConversationMemoryManager(session_factory=test_session_maker)

        def _fake_gen(*args, **kwargs):
            return SimpleNamespace(
                model_name="stub-llm",
                generate_with_telemetry=lambda q, ctx: (f"Synthesized from: {ctx}", 10, 8),
                generate=lambda q, ctx: f"Synthesized from: {ctx}",
                stream_generate=lambda q, ctx: iter([f"Synthesized from: {ctx}"]),
            )

        client = TestClient(srv.app)
        with patch("src.api.server.get_generator", side_effect=_fake_gen):
            r1 = client.post("/api/query", json={"query": "Summarize policy details", "file_hashes": ["hash_only_b"]})
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["citations"][0]["pdf"] == "b.pdf"
            assert rec_ret.calls[-1] is not None

            # Same query UNSCOPED must NOT hit cached scope_b response!
            r2 = client.post("/api/query", json={"query": "Summarize policy details"})
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["citations"][0]["pdf"] == "a.pdf"
            assert rec_ret.calls[-1] is None

            # Streaming endpoint forwards file_hashes cleanly
            with client.stream(
                "POST",
                "/api/query/stream",
                json={"query": "Stream scoped question", "file_hashes": ["hash_only_b"]},
            ) as sr:
                assert sr.status_code == 200
                body = sr.read().decode("utf-8")
                assert "b.pdf" in body
                assert rec_ret.calls[-1] is not None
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
        srv.vector_store = orig_vs
        srv.retriever = orig_ret
        srv.embedder = orig_emb
        srv.ingestion_pipeline = orig_ing
        srv.job_manager = orig_job
        srv.agentic_pipeline = orig_pipe
        srv.memory_manager = orig_mem
