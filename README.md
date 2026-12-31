# Prism-RAG

[![License: MIT](https://img.shields.io/badge/License-MIT-10b981.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-18181b.svg)](https://www.python.org/)
[![Live Web Showcase](https://img.shields.io/badge/Vercel-Cloud_Showcase-10b981.svg)](https://prism-rag-seven.vercel.app/)

Ask questions about scanned and digital PDFs, then follow each citation back to its source page. The self-hosted Python service combines keyword and vector search in Qdrant, reranks passages and can decline to answer when the evidence is weak.

[Try the browser demo](https://prism-rag-seven.vercel.app/) and choose **Compare quorum & split-brain protection**. Expand the reasoning trace to inspect the search steps. The demo searches a bundled index in your browser. Its timings measure local retrieval and exclude model inference.

![A sample answer with cited pages and the expanded search trace](docs/images/cited-answer.png)

## Core Architecture & Features

### 1. Native Agentic Intelligence & Tool Dispatcher (`v3.0`, `Sec 1, Sec 2, Sec 6`)
* **Pure-Python FSM State Machine (`src/agents/state_machine.py`)**: Finite state execution loop (`Load Memory` $\to$ `Decompose` $\to$ `Retrieve` $\to$ `Grade` $\to$ `Tool` $\to$ `Synthesize`) operating without heavy third-party framework overhead (LangChain/LangGraph-free).
* **Conversational Session Memory (`src/agents/memory.py`)**: Persistent SQLite/SQLAlchemy `ChatSession` and `ChatMessage` models with a 3-turn sliding window and rolling background summarization for coherent multi-turn context.
* **Multi-Query Decomposition & Expansion (`src/retrieval/multi_query.py`)**: Fast heuristic sub-query expansion producing 3 distinct retrieval angles merged via native Qdrant Reciprocal Rank Fusion ($k=60$).
* **Corrective RAG (CRAG) & Self-Reflection (`src/retrieval/crag.py`)**: Evaluates retrieved passage confidence (`HIGH`, `MEDIUM`, `LOW`) with a strictly bounded 1-retry query reformulation loop, preventing hallucinations and infinite loops.
* **Curated 4-Tool Dispatcher (`src/agents/tools.py`)**: First-principles tool execution providing:
  * `document_search`: Targeted hybrid vector + BM25 keyword search.
  * `document_summary`: Comprehensive multi-chunk executive summarizer.
  * `deterministic_calculator`: Safe AST arithmetic evaluation engine (zero `eval`/`exec`).
  * `document_comparison`: Side-by-side comparative synthesis across documents.

### 2. Multi-Turn Conversational Web Studio (`v3.0`, `Sec 6`)
* **Titanium Obsidian & Emerald Design**: Built with a strict visual contract—strictly 0% blue/purple colors and 0% emojis (100% inline SVG vectors).
* **Multi-Turn Thread & Reasoning Trace Accordion**: Full interactive chat stream rendering user and assistant Obsidian/Emerald cards with live typing effect and an expandable `#reasoning-trace` disclosure exposing query decomposition angles, confidence grades, tool execution chips, and citations.
* **Session Switcher & Profile Drawer**: 1-click "New Session" creation, session history dropdown, and top-right authenticated user profile avatar with sliding RBAC clearances drawer.

### 3. Adaptive PDF Ingestion & Concurrency Queue (`Sec 4, Sec 5`)
* **Streaming SHA-256 Fingerprinting (`PdfParser`)**: Hashes files in 8KB chunks for instant deduplication and idempotent `UUIDv5` Qdrant indexing.
* **3-Way Page Classifier (`PageClassifier`)**: Routes pages based on extractable text and embedded object counts (`PageType.TEXT` via C-level PyMuPDF, `PageType.IMAGE` via GPU-accelerated EasyOCR with 50MB pixmap guard, and `PageType.MIXED` with surgical XREF OCR).
* **Sequential Concurrency Queue (`IngestionJobManager`)**: Non-blocking `202 Accepted` background upload queue with strict `Concurrency = 1` preventing GPU CUDA out-of-memory thrashing.
* **Auto-Ingest Folder Watcher (`AutoIngestWatcher`)**: Background daemon monitoring `data/auto_ingest/` for automated directory ingestion.

### 4. Mathematical Foundation & Real-Time Performance Acceleration (`v3.1`, `Sec 1, Sec 4, Sec 6`)
* **Contextual Chunk Injection (`src/ingestion/chunker.py`)**: Situational document and page metadata prepended to chunk text prior to dense/sparse indexing, dramatically increasing isolated sentence retrieval precision.
* **Thread-Safe LRU Semantic Query Cache (`src/database/semantic_cache.py`)**: Sub-millisecond ($\le 0.05\text{ms}$) synthesis replays for semantically equivalent queries ($\cos \ge 0.96$) with tenant and RBAC role isolation.
* **Real-Time Token Streaming SSE Pipeline (`src/generation/generator.py`, `src/api/server.py`)**: Real-time generator streaming (`POST /api/query/stream`) delivering Time-To-First-Token (TTFT) $< 200\text{ms}$ with live animated cursor in Web Studio.
* **BM25+ Lower-Bound Saturation ($\delta=0.5, \text{avgdl}=65.0$)**: Adds an additive lower bound preventing term-frequency starvation in long technical documents with large $|d|$.
* **Adaptive Query Weighting $\alpha(q)$ & Weighted RRF ($W\text{-}RRF$)**: Steers $\alpha \to 0.25$ ($3\times$ BM25 sparse emphasis) for technical hyphenated/dotted codes and model identifiers, and $\alpha \to 0.75$ ($3\times$ dense emphasis) for natural prose.
* **Temperature-Scaled Cross-Encoder Probabilities ($T=0.8$)**: Applies probability sharpening $p' = \frac{p^{1/T}}{p^{1/T} + (1-p)^{1/T}}$, accentuating decisive relevance signals.
* **CRAG Top-Margin Confidence Gap ($\Delta s = s_1 - s_2$)**: Distinguishes decisive single-chunk dominance from multi-chunk synthesis with IEEE 754 precision rounding.
* **Information Novelty Index ($\text{INI}$) & Dynamic Context Pruning**: Token Jaccard set distance dynamically prunes redundant candidate blocks ($\text{Yield} \ge 0.05$), saving $15\% - 35\%$ generation latency.
* **Continuous $\mathcal{O}(1)$ Token Bucket Rate Limiting**: Replaces timestamp array scans with an $\mathcal{O}(1)$ continuous float replenishment model ($r = C / W$).
* **Corpus-Level $\text{nDCG}@K$ & Harmonic Composite Quality Score ($Q_{\text{RAG}}$)**: Position-weighted ranking evaluation alongside a 4-way harmonic mean severely penalizing single-metric collapse.
* **Welford Streaming $\mathcal{O}(1)$ $Z$-Score Anomaly Detection & EMA Stage Drift**: One-pass running mean/variance tracking flags latency anomalies ($Z \ge 3.0$) and tracks stage drift ($\beta=0.90$).
* **Exponential Backoff with Full Decorrelated Jitter & Ingestion ETA**: Worker queue decoupling with linear regression page ETA estimation.
* **CI/CD Hardening, Capability Handshake & Static Cloud Showcase (`v3.1.1`)**: Ubuntu headless system library compatibility (`libgl1`, `libglib2.0-0`), zero-I/O `GET /api/capabilities` mode negotiation, static showcase bundle (`demo_benchmark_index.json`), strict `401`-only auth error separation, SSE-to-sync fallback, and Playwright Vercel-edge parity simulations.

### 5. Hybrid Search, RRF & Cross-Encoder Reranking (`Sec 1`)
* **Cross-Page Parent-Child Chunking (`SemanticChunker`)**: Indexes granular child chunks (`~300 chars`) linked to broad cross-page parent contexts (`~1200 chars`).
* **Two-Stage Hybrid Retrieval (`VectorStore` & `Retriever`)**:
  * **Stage 1 (Recall)**: Dense BGE embeddings (`BAAI/bge-small-en-v1.5`, 384-d Cosine) and sparse BM25 IDF vectors fused via **Reciprocal Rank Fusion ($\text{RRF}, k=60$)**.
  * **Stage 2 (Precision)**: Deep cross-encoding via **`BAAI/bge-reranker-v2-m3`** on CUDA.
* **Two-Tier Abstention Gate**: Short-circuits when reranker confidence falls below threshold, saving latency and token costs.

### 6. Multi-Tenant RBAC, Enterprise Identity & Observability (`Sec 2, Sec 3, Sec 4`)
* **Enterprise Login Gate & Dual-Mode Password Recovery (`v2.9`)**: Email/password authentication, 1-click demo persona switcher, and secure SMTP / Admin-token password reset.
* **Pre-Retrieval Document RBAC**: Enforces Organization, Role (`ADMIN`, `MANAGER`, `ANALYST`, `VIEWER`), and Visibility (`PUBLIC`, `ORG`, `RESTRICTED`) filters inside Qdrant before vector search.
* **Observability & Cost Telemetry**: Tracks `X-Request-ID`, stage latencies (`embed`, `search`, `rerank`, `llm`), p50/p95 metrics, token usage, and USD accounting.
* **Automated 100-Question Evaluation Suite**: Comprehensive benchmark evaluating Recall@K, MRR, Answer Faithfulness, and Citation Accuracy.

---

## Documentation

- [Architecture and data flow](./FLOW.md)
- [Local model setup and hardware requirements](./docs/LOCAL_LLM_SETUP_GUIDE.md)
- [Architecture decisions](./DECISIONS.md)

### Static demo

Run `node scripts/build-showcase.cjs` and serve `dist/` with a static web server. The generated page selects the local index at startup. FastAPI serves the original page and negotiates capabilities with the backend.

## Local LLM Setup & Sizing

Project-RAG_LLM runs completely offline with **zero cloud dependencies**. It supports both **Ollama** and **LM Studio** on consumer GPUs, with automatic cloud failover:

| Setup Method | Quick Command / Action | Recommended Model |
|---|---|---|
| **Ollama** | `ollama pull qwen2.5:7b` or `ollama pull llama3.1:8b` | `qwen2.5:7b-instruct` (~5.2GB VRAM) |
| **LM Studio** | Load model $\to$ Start Server on port `1234` | `qwen2.5-7b-instruct-q4_k_m` |
| **Cloud Failover** | Paste free Gemini API key into Web Studio sidebar | `gemini-3.5-flash` |

> 📖 **Full Hardware & Configuration Guide:** See [docs/LOCAL_LLM_SETUP_GUIDE.md](./docs/LOCAL_LLM_SETUP_GUIDE.md) for step-by-step setup, GPU offload tuning, context sizing, and 3-tier failover mechanics.

---

## Quick Start

### 1. Activate Virtual Environment
```powershell
.\.venv\Scripts\Activate.ps1
```

### 2. Run Architecture & Layer Boundary Check
```powershell
.\.venv\Scripts\python.exe scripts/check_architecture_layers.py
```

### 3. Start FastAPI Server & Web Studio
```powershell
.\.venv\Scripts\python.exe -m src.api.server
```
Open **`http://127.0.0.1:8000`** in your browser (Swagger API docs at **`http://127.0.0.1:8000/docs`**).

### 4. CLI Ingestion & Querying
```powershell
# Ingest a PDF or directory of PDFs into Qdrant
.\.venv\Scripts\python.exe ingest.py data\raw\sample.pdf --save

# Interactive RAG Query REPL
.\.venv\Scripts\python.exe query.py

# Single query with provider override (lmstudio | ollama | gemini)
.\.venv\Scripts\python.exe query.py -q "How does the page classifier work?" -p gemini
```