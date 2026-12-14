"""Playwright Vercel-Parity & Browser Chaos Simulation Suite (Phase 3.1.1 Wave 3).

Runs two isolated browser simulation modes on ephemeral localhost ports
without touching live `data/metadata.db`, `data/vectordb/`, or `data/auto_ingest/`:
  - Mode A: Vercel Static Edge Mirror (`src/api/static/` + `404` for `/api/*`)
  - Mode B: Full-Stack Chaos Proxy (isolated ephemeral FastAPI + Playwright `page.route()`)
"""

from __future__ import annotations

import functools
import hashlib
import http.server
import json
import math
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import fitz
from playwright.sync_api import Page, sync_playwright

ROOT_DIR = Path(__file__).resolve().parents[2]
STATIC_DIR = ROOT_DIR / "src" / "api" / "static"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _VercelStaticHandler(http.server.SimpleHTTPRequestHandler):
    """Mimics Vercel static hosting with cleanUrls and 404 on /api/*."""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_api_404(self) -> None:
        body = b"<!doctype html><html><body>404: NOT_FOUND</body></html>"
        self.send_response(404)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith("/api/"):
            self._send_api_404()
            return
        clean_path = self.path.split("?", 1)[0]
        if clean_path.startswith("/static/"):
            clean_path = clean_path[len("/static") :]
        if clean_path == "/" or not Path(STATIC_DIR / clean_path.lstrip("/")).exists():
            self.path = "/index.html"
        else:
            self.path = clean_path
        super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
        if self.path.startswith("/api/"):
            self._send_api_404()
            return
        self.send_error(405)

    def do_DELETE(self) -> None:  # noqa: N802
        if self.path.startswith("/api/"):
            self._send_api_404()
            return
        self.send_error(405)


def _start_vercel_mirror() -> tuple[http.server.ThreadingHTTPServer, int]:
    port = _free_port()
    handler = functools.partial(_VercelStaticHandler, directory=str(STATIC_DIR))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


class _SimFakeEmbedder:
    """Fast deterministic embedder avoiding model/GPU startup in chaos simulation."""

    def embed_query(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.strip().lower().encode("utf-8")).digest()
        raw = [float(b) + 1.0 for b in digest[:8]]
        norm = math.sqrt(sum(v * v for v in raw))
        return [v / norm for v in raw]


def _start_ephemeral_fastapi(tmp_dir: Path) -> tuple[Any, int, Any]:
    import uvicorn
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    sys.path.insert(0, str(ROOT_DIR))
    import src.agents.memory as mem_mod
    import src.agents.tools as tools_mod
    import src.auth.security as sec
    import src.database.relational as rel
    import src.jobs.ingestion_worker as ing
    from src.agents.memory import ConversationMemoryManager
    from src.api import server as api_server
    from src.config import settings
    from src.database.models import Base
    from src.database.semantic_cache import reset_semantic_cache

    orig_state = {
        "database_url": settings.database_url,
        "pdf_upload_dir": settings.pdf_upload_dir,
        "vector_db_dir": settings.vector_db_dir,
        "auto_ingest_dir": settings.auto_ingest_dir,
        "gemini_api_key": settings.gemini_api_key,
        "engine": rel.engine,
        "session": rel.SessionLocal,
        "singletons": (
            api_server.embedder,
            api_server.vector_store,
            api_server.retriever,
            api_server.ingestion_pipeline,
            api_server.job_manager,
            api_server.auto_ingest_watcher,
            api_server.memory_manager,
            api_server.agentic_pipeline,
        ),
    }

    for sub in ("uploads", "vectordb", "auto_ingest"):
        (tmp_dir / sub).mkdir(parents=True, exist_ok=True)

    db_path = tmp_dir / "sim_metadata.db"
    db_url = f"sqlite:///{db_path}"
    settings.database_url = db_url
    settings.pdf_upload_dir = tmp_dir / "uploads"
    settings.vector_db_dir = tmp_dir / "vectordb"
    settings.auto_ingest_dir = tmp_dir / "auto_ingest"
    settings.gemini_api_key = None

    test_engine = create_engine(db_url, connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=test_engine)
    TestingSessionLocal = sessionmaker(
        bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False
    )

    rel.engine = test_engine
    rel.SessionLocal = TestingSessionLocal
    api_server.SessionLocal = TestingSessionLocal
    api_server.db_session_factory = TestingSessionLocal
    sec.SessionLocal = TestingSessionLocal
    ing.SessionLocal = TestingSessionLocal
    mem_mod.SessionLocal = TestingSessionLocal
    tools_mod.SessionLocal = TestingSessionLocal

    rel.init_db()
    sec.seed_demo_accounts()
    reset_semantic_cache()

    fake_embedder = _SimFakeEmbedder()
    fake_vector_store = MagicMock()
    fake_vector_store.embedder = fake_embedder
    fake_vector_store.list_documents.return_value = []
    fake_retriever = MagicMock()
    fake_retriever.embedder = fake_embedder

    def _sim_retrieve(query: str, **kwargs: Any) -> dict[str, Any]:
        if "SLOW_RACE_1" in query:
            time.sleep(0.8)
            snippet = "STALE_RACE_RESPONSE_1"
        elif "FAST_RACE_2" in query:
            snippet = "FRESH_RACE_RESPONSE_2"
        else:
            snippet = "AES-256 encryption enforced."
        return {
            "context": f"--- Document: compliance_policy.pdf (Page 1) ---\n{snippet}",
            "results": [
                {
                    "text": snippet,
                    "parent_id": "comp-p1",
                    "score": 0.91,
                    "metadata": {
                        "source_pdf": "compliance_policy.pdf",
                        "page_number": 1,
                        "page_end": 1,
                        "parent_id": "comp-p1",
                        "file_hash": "hash-comp-01",
                        "contextual_header": "[Document: compliance_policy.pdf | Page: 1]",
                    },
                }
            ],
            "abstained": False,
            "abstention_reason": None,
            "top_score": 0.91,
            "mode": "hybrid_rerank",
        }

    fake_retriever.retrieve.side_effect = _sim_retrieve

    api_server.embedder = fake_embedder
    api_server.vector_store = fake_vector_store
    api_server.retriever = fake_retriever
    api_server.ingestion_pipeline = MagicMock()
    api_server.job_manager = MagicMock()
    api_server.auto_ingest_watcher = None
    api_server.memory_manager = ConversationMemoryManager(session_factory=lambda: api_server.SessionLocal())
    api_server.agentic_pipeline = MagicMock()

    def _override_get_db():
        with TestingSessionLocal() as s:
            yield s

    api_server.app.dependency_overrides[rel.get_db] = _override_get_db

    port = _free_port()
    config = uvicorn.Config(api_server.app, host="127.0.0.1", port=port, log_level="error")
    uv_server = uvicorn.Server(config)
    thread = threading.Thread(target=uv_server.run, daemon=True)
    thread.start()

    deadline = time.time() + 15.0
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.25):
                break
        except OSError:
            time.sleep(0.1)

    def _cleanup() -> None:
        uv_server.should_exit = True
        thread.join(timeout=3.0)
        api_server.app.dependency_overrides.pop(rel.get_db, None)
        settings.database_url = orig_state["database_url"]
        settings.pdf_upload_dir = orig_state["pdf_upload_dir"]
        settings.vector_db_dir = orig_state["vector_db_dir"]
        settings.auto_ingest_dir = orig_state["auto_ingest_dir"]
        settings.gemini_api_key = orig_state["gemini_api_key"]
        rel.engine = orig_state["engine"]
        orig_sess = orig_state["session"]
        rel.SessionLocal = orig_sess
        api_server.SessionLocal = orig_sess
        api_server.db_session_factory = orig_sess
        sec.SessionLocal = orig_sess
        ing.SessionLocal = orig_sess
        mem_mod.SessionLocal = orig_sess
        tools_mod.SessionLocal = orig_sess
        (
            api_server.embedder,
            api_server.vector_store,
            api_server.retriever,
            api_server.ingestion_pipeline,
            api_server.job_manager,
            api_server.auto_ingest_watcher,
            api_server.memory_manager,
            api_server.agentic_pipeline,
        ) = orig_state["singletons"]
        test_engine.dispose()
        reset_semantic_cache()

    return uv_server, port, _cleanup


def _attach_error_listeners(page: Page) -> tuple[list[str], list[str]]:
    console_errors: list[str] = []
    page_errors: list[str] = []

    def on_console(msg: Any) -> None:
        if msg.type == "error":
            text = msg.text
            # Ignore expected network logs triggered by deliberate 404/405/429/500 chaos routes
            if (
                "Failed to load resource" in text
                or "Rate limit exceeded (HTTP 429)" in text
                or "Query execution error" in text
                or "SSE streaming error" in text
            ):
                return
            console_errors.append(text)

    page.on("console", on_console)
    page.on("pageerror", lambda err: page_errors.append(str(err)))
    return console_errors, page_errors


def run_mode_a_vercel_mirror(playwright: Any) -> dict[str, Any]:
    server, port = _start_vercel_mirror()
    base_url = f"http://127.0.0.1:{port}"
    browser = playwright.chromium.launch(headless=True)
    context = browser.new_context(viewport={"width": 1280, "height": 800})
    page = context.new_page()
    console_errors, page_errors = _attach_error_listeners(page)

    try:
        page.goto(base_url, wait_until="networkidle")
        page.wait_for_selector("#doc-list .doc-card", timeout=8000)

        body_text = page.inner_text("body")
        assert "AUTH ERROR" not in body_text, "Unexpected AUTH ERROR on static Vercel mirror"
        assert "Auth Error" not in body_text, "Unexpected Auth Error badge on static Vercel mirror"
        assert page.locator("#login-gate-overlay").evaluate(
            "el => el.classList.contains('hidden')"
        ), "Login gate should remain hidden in static showcase mode"
        assert page.locator("#cloud-demo-banner").is_visible(), "Cloud Showcase banner must be visible"

        # Verify 3 benchmark docs loaded on boot from demo_benchmark_index.json without schema drift
        doc_items = page.locator("#doc-list .doc-card")
        assert doc_items.count() == 3, f"Expected 3 benchmark docs on boot, got {doc_items.count()}"
        docs_text = page.locator("#doc-list").inner_text()
        assert "0 pages" not in docs_text and "undefined" not in docs_text.lower(), (
            f"Schema drift detected in doc cards: {docs_text}"
        )

        # Expand collapsible Document Ingestion accordion (starts collapsed by default in Option A)
        page.locator("#accordion-ingest-trigger").click()
        page.wait_for_selector("#drop-zone", state="visible", timeout=3000)

        # Verify upload dropzone is ENABLED for in-browser PDF, TXT, and MD ingestion
        upload_hint = page.locator("#drop-zone").first.inner_text()
        assert len(upload_hint.strip()) > 0, "Upload guidance missing"
        assert page.locator("#drop-zone").get_attribute("aria-disabled") == "false"
        assert page.locator("#drop-zone").evaluate(
            "el => !el.classList.contains('disabled') && getComputedStyle(el).pointerEvents !== 'none'"
        ), "Upload dropzone should be interactive in showcase mode"
        assert page.locator("#file-input").get_attribute("accept") == ".pdf,.txt,.md"

        # Verify visual persona switching never disables upload or triggers auth gating
        page.locator("#user-profile-btn").click()
        page.locator('.persona-btn[data-persona="viewer_default"]').click()
        page.wait_for_timeout(200)
        assert page.locator("#drop-zone").get_attribute("aria-disabled") == "false"
        assert page.locator("#login-gate-overlay").evaluate(
            "el => el.classList.contains('hidden')"
        ), "Visual persona preview must not show blocking login gate"
        page.locator("#user-profile-btn").click()
        page.locator('.persona-btn[data-persona="admin_default"]').click()
        page.wait_for_timeout(200)

        # Verify in-browser .md, .txt, and FlateDecode-compressed .pdf ingestion + dedup + query + delete
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as up_tmp:
            up_dir = Path(up_tmp)
            md_path = up_dir / "showcase_notes.md"
            md_path.write_text(
                "# NebulaSync Protocol\n\nNebulaSync-7721 uses an atomic ring buffer for zero-copy cache warmups.",
                encoding="utf-8",
            )
            txt_path = up_dir / "showcase_runbook.txt"
            txt_path.write_text(
                "OrionRelay-8803 automatic failover switches standby replicas within 45ms.",
                encoding="utf-8",
            )
            pdf_path = up_dir / "showcase_compressed.pdf"
            pdf_doc = fitz.open()
            pdf_page = pdf_doc.new_page()
            pdf_page.insert_text(
                (50, 72),
                "Hyperion-4410 turbine core operates safely up to 925 Kelvin thermal limit.",
                fontsize=11,
            )
            pdf_doc.save(pdf_path, deflate=True)
            pdf_doc.close()

            page.locator("#file-input").set_input_files([str(md_path), str(txt_path), str(pdf_path)])
            page.wait_for_function(
                "document.querySelectorAll('#doc-list .doc-card').length === 6",
                timeout=8000,
            )

            # Verify duplicate upload triggers deduplication without inflating doc count
            page.locator("#file-input").set_input_files([str(md_path)])
            page.wait_for_timeout(300)
            assert page.locator("#doc-list .doc-card").count() == 6, "Duplicate upload should deduplicate cleanly"

            # Delete one browser-uploaded doc via card delete button
            page.locator('button[aria-label="Delete showcase_runbook.txt"]').click()
            page.wait_for_function(
                "document.querySelectorAll('#doc-list .doc-card').length === 5",
                timeout=5000,
            )

        # Verify grounded showcase queries against uploaded compressed PDF, MD, and baseline index
        chat_input = page.locator("#query-input")
        chat_input.fill("What is the Hyperion-4410 thermal limit?")
        page.locator("#send-btn").click()
        page.wait_for_selector(".msg.msg-ai", timeout=8000)
        assert "925" in page.locator(".msg.msg-ai").last.inner_text(), "Compressed browser PDF query missed context"
        assert "showcase_compressed.pdf" in page.locator(".msg.msg-ai").last.inner_text()

        prev_ai_count = page.locator(".msg.msg-ai").count()
        chat_input.fill("Explain NebulaSync-7721 ring buffer")
        page.locator("#send-btn").click()
        page.wait_for_function(
            f"document.querySelectorAll('.msg.msg-ai').length > {prev_ai_count}",
            timeout=8000,
        )
        assert "showcase_notes.md" in page.locator(".msg.msg-ai").last.inner_text()

        prev_ai_count = page.locator(".msg.msg-ai").count()
        chat_input.fill("What is the quorum formula in AetherDB?")
        page.locator("#send-btn").click()
        page.wait_for_function(
            f"document.querySelectorAll('.msg.msg-ai').length > {prev_ai_count}",
            timeout=8000,
        )
        assistant_msg = page.locator(".msg.msg-ai").last
        assert "quorum" in assistant_msg.inner_text().lower(), "Grounded showcase query missed quorum context"
        assert page.locator(".msg.msg-ai .citation-chip, .msg.msg-ai .citations").count() >= 1, (
            "Expected citations on grounded showcase answer"
        )

        # Verify C1 Document Catalog filename filter & Select All / Clear toolbar
        page.locator("#doc-filter-input").fill("compliance")
        assert page.locator("#doc-list .doc-card").count() == 1
        page.locator("#doc-filter-clear-btn").click()
        assert page.locator("#doc-list .doc-card").count() == 5
        page.locator("#doc-select-all-btn").click()
        assert page.locator("#doc-scope-indicator").inner_text().strip() == "5 selected"
        page.locator("#doc-scope-clear-btn").click()
        assert page.locator("#doc-scope-indicator").inner_text().strip() == "All files"

        # Verify file-scoped retrieval filtering in Document Catalog (choose specific files for search)
        assert page.locator("#doc-scope-indicator").inner_text().strip() == "All files"
        assert page.locator("#doc-scope-clear-btn").evaluate("el => el.classList.contains('hidden')")
        page.locator('input[aria-label="Select compliance_policy.pdf for search"]').click()
        assert page.locator("#doc-scope-indicator").inner_text().strip() == "1 selected"
        assert page.locator("#doc-list .doc-card.selected").count() == 1
        assert not page.locator("#doc-scope-clear-btn").evaluate("el => el.classList.contains('hidden')")

        # Querying an AetherDB question while scoped ONLY to compliance_policy.pdf must abstain cleanly
        expected_abst_count = page.locator(".abstention-banner").count() + 1
        chat_input.fill("What is the quorum formula in AetherDB?")
        page.locator("#send-btn").click()
        page.wait_for_function(
            f"document.querySelectorAll('.abstention-banner').length >= {expected_abst_count}",
            timeout=5000,
        )
        assert "LOW_CONFIDENCE" in page.locator(".abstention-banner").last.inner_text()

        # Clear scope filter back to All files and verify clean reset
        page.locator("#doc-scope-clear-btn").click()
        assert page.locator("#doc-scope-indicator").inner_text().strip() == "All files"
        assert page.locator("#doc-list .doc-card.selected").count() == 0

        # Scope strictly to browser-uploaded showcase_notes.md and verify isolated retrieval
        page.locator('input[aria-label="Select showcase_notes.md for search"]').click()
        assert page.locator("#doc-scope-indicator").inner_text().strip() == "1 selected"
        prev_ai_count = page.locator(".msg.msg-ai").count()
        chat_input.fill("What latency buffer protocol is used?")
        page.locator("#send-btn").click()
        page.wait_for_function(
            f"document.querySelectorAll('.msg.msg-ai').length > {prev_ai_count}",
            timeout=8000,
        )
        scoped_msg_text = page.locator(".msg.msg-ai").last.inner_text()
        assert "showcase_notes.md" in scoped_msg_text and "tech_manual.pdf" not in scoped_msg_text
        page.locator("#doc-scope-clear-btn").click()
        assert page.locator("#doc-scope-indicator").inner_text().strip() == "All files"

        # Verify abstention on both synthetic and natural-language out-of-domain queries
        for ood_q in (
            "xyzzy_nonexistent_quantum_banana_99999",
            "What is the orbital velocity of Jupiter moon Io?",
        ):
            expected_count = page.locator(".abstention-banner").count() + 1
            chat_input.fill(ood_q)
            page.locator("#send-btn").click()
            page.wait_for_function(
                f"document.querySelectorAll('.abstention-banner').length >= {expected_count}",
                timeout=5000,
            )
            assert "LOW_CONFIDENCE" in page.locator(".abstention-banner").last.inner_text(), (
                f"Expected LOW_CONFIDENCE abstention banner for: {ood_q}"
            )

        # Verify Metrics & Profile drawers open cleanly with showcase fallbacks
        page.locator("#toggle-metrics-btn").click()
        page.wait_for_selector("#metrics-status-banner:not(.hidden)", timeout=3000)
        assert "Cloud Showcase" in page.locator("#metrics-status-text").inner_text()
        page.locator("#close-metrics-btn").click()

        page.locator("#user-profile-btn").click()
        page.wait_for_selector("#profile-drawer:not(.hidden)", timeout=3000)
        assert "full-stack backend deployment" in page.locator("#team-users-list").inner_text()
        page.locator("#close-profile-btn").click()

        # Verify 2-row accordion title visibility, segmented visibility selector, crisp close without stutter, and Chat History sidebar
        unclipped = page.evaluate(
            "Array.from(document.querySelectorAll('.accordion-title-group span')).every(el => el.scrollWidth <= el.clientWidth + 1)"
        )
        assert unclipped, "Sidebar accordion heading text clipped horizontally"
        assert page.locator("#doc-visibility-selector .vis-seg-btn").count() == 3
        page.locator('#doc-visibility-selector .vis-seg-btn[data-visibility="RESTRICTED"]').click()
        assert page.locator("#doc-visibility").input_value() == "RESTRICTED"
        assert not page.locator("#doc-roles").evaluate("el => el.classList.contains('hidden')")
        page.locator('#doc-visibility-selector .vis-seg-btn[data-visibility="ORG"]').click()
        assert page.locator("#doc-visibility").input_value() == "ORG"
        assert page.locator("#doc-roles").evaluate("el => el.classList.contains('hidden')")

        page.locator("#accordion-ingest-trigger").click()
        page.wait_for_timeout(320)
        ingest_collapsed = page.locator("#accordion-ingest-body").evaluate(
            "el => el.classList.contains('is-collapsed') && el.offsetHeight === 0"
        )
        assert ingest_collapsed, "Accordion close did not settle cleanly to 0px / is-collapsed"
        assert page.locator("#accordion-history").count() == 1
        assert page.locator("#chat-sessions-list .chat-session-item").count() >= 1
        assert page.locator("#doc-list .doc-type-icon.doc-type-pdf svg").count() >= 1
        assert page.locator("#doc-list .doc-type-icon.doc-type-md svg").count() >= 1
        assert page.locator("#doc-list .motion-check-ghost").count() >= 1
        doc_row_inline = page.evaluate(
            """() => {
              const cards = Array.from(document.querySelectorAll('#doc-list .doc-card'));
              return cards.length > 0 && cards.every((card) => {
                if (getComputedStyle(card).display !== 'flex') return false;
                const main = card.querySelector('.doc-card-main');
                const del = card.querySelector('.doc-delete-btn');
                if (!main || !del) return true;
                return Math.abs(del.getBoundingClientRect().top - main.getBoundingClientRect().top) < 16;
              });
            }"""
        )
        assert doc_row_inline, "Document catalog card delete button wrapped onto a second line"
        assert page.locator("#composer-files-strip.hidden").count() == 1
        assert page.locator("#composer-model-bar").count() == 0
        assert page.locator("#composer-mode-pill").count() == 0
        assert page.locator("#composer-model-dot").count() == 0
        assert page.locator("#query-form #composer-model-trigger").count() == 1
        page.locator('input[aria-label="Select compliance_policy.pdf for search"]').click()
        page.wait_for_timeout(240)
        assert page.locator("#doc-scope-indicator").inner_text().strip() == "1 selected"
        tick_visible = page.evaluate(
            """() => {
              const card = document.querySelector('#doc-list .doc-card.selected');
              if (!card) return false;
              const p = card.querySelector('.motion-check-path');
              if (!p) return false;
              const cs = getComputedStyle(p);
              return parseFloat(cs.opacity || '0') >= 0.99;
            }"""
        )
        assert tick_visible, "Checked Motion checkbox tick path remained invisible after direct click"
        assert page.locator("#composer-files-strip .composer-file-chip").count() == 1
        strip_fits = page.evaluate(
            """() => {
              const strip = document.getElementById('composer-files-strip');
              if (!strip) return false;
              const sr = strip.getBoundingClientRect();
              return Array.from(strip.children).every((ch) => {
                const r = ch.getBoundingClientRect();
                return r.left >= sr.left - 1 && r.right <= sr.right + 1;
              });
            }"""
        )
        assert strip_fits, "Composer file chips overflowed horizontally outside #composer-files-strip"
        page.locator("#composer-files-strip .composer-file-chip").first.click()
        assert page.locator("#doc-scope-indicator").inner_text().strip() == "All files"
        assert page.locator("#composer-files-strip.hidden").count() == 1
        page.locator("#composer-model-trigger").click()
        page.wait_for_selector("#engine-config-section", state="visible", timeout=3000)
        page.locator('#provider-selector [data-provider="gemini"]').click()
        assert page.locator("#composer-model-trigger").get_attribute("data-provider-active") == "gemini"
        assert page.locator("#composer-model-trigger").get_attribute("data-key-state") == "missing"
        page.locator("#gemini-api-key").fill("AIzaSyTestLightGreenState999")
        assert page.locator("#composer-model-trigger").get_attribute("data-key-state") == "ready"
        page.locator("#gemini-api-key").fill("")
        assert page.locator("#composer-model-trigger").get_attribute("data-key-state") == "missing"
        page.locator("#close-profile-btn").click()

        assert not console_errors, f"Mode A console errors: {console_errors}"
        assert not page_errors, f"Mode A page errors: {page_errors}"
        return {"mode": "A_vercel_mirror", "status": "PASSED", "docs_loaded": 5}
    finally:
        context.close()
        browser.close()
        server.shutdown()


def run_mode_b_chaos_proxy(playwright: Any) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        _uv_server, port, cleanup = _start_ephemeral_fastapi(Path(tmp))
        base_url = f"http://127.0.0.1:{port}"
        browser = playwright.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1280, "height": 800})
        page = context.new_page()
        console_errors, page_errors = _attach_error_listeners(page)

        try:
            # 1. Seed REAL corrupted localStorage keys before boot
            page.add_init_script(
                """
                localStorage.setItem('rag_access_token', 'corrupted.jwt.token');
                localStorage.setItem('rag_active_session_id', '999999');
                localStorage.setItem('rag_gemini_api_key', '   ');
                """
            )
            page.goto(base_url, wait_until="networkidle")
            page.wait_for_timeout(400)
            assert page.locator("#login-gate-overlay").evaluate(
                "el => el.classList.contains('hidden')"
            ), "Corrupted token should recover cleanly in open-access mode without locking UI"

            # 2a. SSE 405 sync downgrade + degraded_extractive badge + XSS payload
            page.route(
                "**/api/query/stream",
                lambda route: route.fulfill(
                    status=405,
                    content_type="application/json",
                    body=json.dumps({"detail": "Method Not Allowed"}),
                ),
            )
            page.route(
                "**/api/query",
                lambda route: route.fulfill(
                    status=200,
                    content_type="application/json",
                    body=json.dumps(
                        {
                            "answer": "Downgraded sync answer.",
                            "abstained": False,
                            "provider_status": "degraded_extractive",
                            "provider_fallback": True,
                            "citations": [
                                {
                                    "pdf": "<img src=x onerror=window.__xss=1>Spec.pdf",
                                    "page": 1,
                                    "snippet": "<script>window.__xss=1</script>Safe text",
                                    "score": 0.88,
                                }
                            ],
                            "telemetry": {"total_latency_ms": 42, "prompt_tokens": 5, "completion_tokens": 5, "estimated_cost_usd": 0.0},
                        }
                    ),
                ),
            )

            page.locator("#query-input").fill("Test sync downgrade and XSS")
            page.locator("#send-btn").click()
            page.wait_for_selector(".provider-notice-badge", timeout=5000)
            assert page.evaluate("window.__xss === undefined"), "XSS payload executed!"
            assert "Downgraded sync answer." in page.inner_text("body")
            assert "Extractive Grounded Synthesis" in page.locator(".provider-notice-badge").last.inner_text()

            # 2b. Non-session 404 on /api/query/stream must downgrade to sync /api/query
            page.unroute("**/api/query/stream")
            page.unroute("**/api/query")
            page.route(
                "**/api/query/stream",
                lambda route: route.fulfill(
                    status=404,
                    content_type="application/json",
                    body=json.dumps({"detail": "Endpoint not deployed"}),
                ),
            )
            page.route(
                "**/api/query",
                lambda route: route.fulfill(
                    status=200,
                    content_type="application/json",
                    body=json.dumps(
                        {
                            "answer": "Synced after 404 downgrade.",
                            "abstained": False,
                            "provider_status": "live",
                            "provider_fallback": False,
                            "citations": [],
                            "telemetry": {"total_latency_ms": 20, "prompt_tokens": 3, "completion_tokens": 4, "estimated_cost_usd": 0.0},
                        }
                    ),
                ),
            )
            page.locator("#query-input").fill("Test endpoint 404 downgrade")
            page.locator("#send-btn").click()
            page.wait_for_function(
                "document.body.innerText.includes('Synced after 404 downgrade.')",
                timeout=5000,
            )

            # 3. Mid-stream SSE abort recovery (truncated stream without done: true)
            page.unroute("**/api/query/stream")
            page.route(
                "**/api/query/stream",
                lambda route: route.fulfill(
                    status=200,
                    content_type="text/event-stream",
                    body='data: {"token": "Partial "}\n\ndata: {"token": "streamed "}\n\n',
                ),
            )
            page.locator("#query-input").fill("Test mid-stream abort")
            page.locator("#send-btn").click()
            page.wait_for_selector(".partial-stream-banner", timeout=5000)
            assert "Partial streamed" in page.inner_text("body"), "Partial stream tokens lost"
            assert "Stream interrupted" in page.locator(".partial-stream-banner").last.inner_text()
            assert page.locator(".partial-stream-banner .retry-query-btn").count() >= 1

            # 4. Double-submit rapid Enter AbortController race safety (uvicorn-delayed 1st vs fast 2nd)
            page.unroute("**/api/query/stream")
            page.unroute("**/api/query")
            page.locator("#query-input").fill("SLOW_RACE_1")
            page.locator("#query-input").press("Enter")
            page.wait_for_timeout(120)
            page.locator("#query-input").fill("FAST_RACE_2")
            page.locator("#query-input").press("Enter")
            page.wait_for_function(
                "document.body.innerText.includes('FRESH_RACE_RESPONSE_2')",
                timeout=8000,
            )
            page.wait_for_timeout(1000)
            body_after_race = page.inner_text("body")
            assert "FRESH_RACE_RESPONSE_2" in body_after_race
            assert "STALE_RACE_RESPONSE_1" not in body_after_race, "Stale aborted stream overwrote fresh response!"

            # 5. 429 Retry-After burst recovery
            page.unroute("**/api/query/stream")
            page.route(
                "**/api/query/stream",
                lambda route: route.fulfill(
                    status=429,
                    headers={"Retry-After": "2"},
                    content_type="application/json",
                    body=json.dumps({"detail": "Rate limit exceeded"}),
                ),
            )
            page.locator("#query-input").fill("Trigger 429")
            page.locator("#send-btn").click()
            page.wait_for_selector(".query-error-card", timeout=5000)
            err_card_text = page.locator(".query-error-card").last.inner_text()
            assert "HTTP 429" in err_card_text and "Retry after 2s" in err_card_text, (
                f"Expected Retry-After text in error card, got: {err_card_text}"
            )
            assert page.locator(".query-error-card .retry-query-btn").count() >= 1

            # 6. Metrics & Profile Drawer 500 resilience
            page.route(
                "**/api/metrics**",
                lambda route: route.fulfill(
                    status=500,
                    content_type="application/json",
                    body=json.dumps({"detail": "Internal Server Error"}),
                ),
            )
            page.route(
                "**/api/auth/users**",
                lambda route: route.fulfill(
                    status=500,
                    content_type="application/json",
                    body=json.dumps({"detail": "Internal Server Error"}),
                ),
            )
            page.route(
                "**/api/config/storage-status**",
                lambda route: route.fulfill(
                    status=500,
                    content_type="application/json",
                    body=json.dumps({"detail": "Internal Server Error"}),
                ),
            )

            page.locator("#toggle-metrics-btn").click()
            page.wait_for_selector("#metrics-status-banner:not(.hidden)", timeout=3000)
            assert "HTTP 500" in page.locator("#metrics-status-text").inner_text()
            page.locator("#close-metrics-btn").click()

            page.locator("#user-profile-btn").click()
            page.wait_for_selector("#profile-drawer:not(.hidden)", timeout=3000)
            page.wait_for_function(
                "document.getElementById('team-users-list').innerText.includes('500')",
                timeout=3000,
            )
            page.locator("#close-profile-btn").click()

            # 6b. Sidebar Chat History column reflects live backend sessions & allows creation/switching
            assert page.locator("#chat-sessions-list .chat-session-item").count() >= 1
            prev_sess_count = page.locator("#chat-sessions-list .chat-session-item").count()
            page.locator("#workspace-new-session-btn").click()
            page.wait_for_function(
                f"document.querySelectorAll('#chat-sessions-list .chat-session-item').length >= {prev_sess_count + 1}",
                timeout=4000,
            )

            # 7. Mobile 375x812 zero-horizontal-overflow & control bounds check
            page.set_viewport_size({"width": 375, "height": 812})
            page.wait_for_timeout(300)
            overflow = page.evaluate(
                "document.documentElement.scrollWidth > document.documentElement.clientWidth"
            )
            assert not overflow, "Horizontal overflow detected at 375x812 mobile viewport"
            for btn_sel in ("#send-btn", "#user-profile-btn", "#toggle-metrics-btn", "#workspace-new-session-btn"):
                box = page.locator(btn_sel).bounding_box()
                assert box is not None and box["x"] >= 0 and (box["x"] + box["width"]) <= 375.5, (
                    f"Mobile control out of viewport bounds for {btn_sel}: {box}"
                )

            assert not console_errors, f"Mode B console errors: {console_errors}"
            assert not page_errors, f"Mode B page errors: {page_errors}"
            return {"mode": "B_chaos_proxy", "status": "PASSED", "mobile_overflow": False}
        finally:
            context.close()
            browser.close()
            cleanup()


def main() -> int:
    with sync_playwright() as p:
        res_a = run_mode_a_vercel_mirror(p)
        print(f"PASS {res_a}")
        res_b = run_mode_b_chaos_proxy(p)
        print(f"PASS {res_b}")
    print("ALL PLAYWRIGHT SIMULATIONS PASSED (Mode A + Mode B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
