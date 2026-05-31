# Document Q&A

A Retrieval-Augmented Generation (RAG) web app that lets you upload documents and ask questions about them using natural language. Answers are grounded in the uploaded content, with source citations.

## Features

- Upload **PDF, DOCX, Markdown, or plain-text** files
- Automatic chunking, embedding, and FAISS + BM25 indexing
- **Three retrieval modes** — Semantic (FAISS), Keyword (BM25), Hybrid (RRF fusion)
- **Role-based answers** — General, Product Manager, or Sales framing
- **Document chunk preview** — see the exact text passage used for each answer
- **Query match score** per source — shows how closely each cited page matched your question
- Powered by **Groq** (`llama-3.3-70b-versatile`) for fast LLM inference
- **Streamlit** chat UI with expandable source citations
- Persistent chat history within a session
- Multi-document support with diversity-aware retrieval

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/ai-doc-assistant.git
cd ai-doc-assistant
```

### 2. Create a virtual environment

```bash
python3.10 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment

```bash
cp .env.example .env
# Edit .env and add your Groq API key
```

Get a free Groq API key at [console.groq.com](https://console.groq.com).

### 5. Run the app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

## Usage

1. Set your Groq API key in `.env` (or it will be read from the environment).
2. Upload one or more documents using the file uploader.
3. Click **Analyze Documents** — the app will chunk and embed your documents.
4. Choose a **Retrieval Algorithm** in the sidebar: Semantic / Keyword (BM25) / Hybrid (RRF).
5. Choose an **Answer Style**: General / Product Manager / Sales.
6. Type a question in the chat box and press Enter.
7. Expand **Sources** under any answer to see cited pages, their query match score, and the matched text chunk.

## Project Structure

```
ai-doc-assistant/
├── app.py                          # Streamlit UI (sidebar + chat interface)
├── requirements.txt                # Python dependencies
├── .env.example                    # Template for environment variables
├── .gitignore
├── README.md                       # This file
├── .streamlit/
│   └── config.toml                 # Streamlit config (hides Deploy button)
└── src/
    ├── __init__.py
    ├── document_loader.py          # File parsing (PDF/DOCX/MD/TXT)
    │                                 └─ Magic-byte detection + UTF-8 tolerance
    ├── chunker.py                  # Text splitting (1000 char / 100 overlap)
    │                                 └─ Sliding-window with boundary-preserving
    ├── embeddings.py               # Embedding layer (all-MiniLM-L6-v2)
    │                                 └─ Module-level singleton for caching
    ├── vector_store.py             # Vector index wrapper
    │                                 ├─ FAISS IndexFlatL2 (semantic search)
    │                                 ├─ BM25Okapi (keyword search)
    │                                 ├─ Hybrid mode (RRF fusion)
    │                                 └─ Diverse mode (per-source top-k)
    └── qa_chain.py                 # RAG orchestration
                                      ├─ _retrieve_chunks() — dispatch retrieval
                                      ├─ _build_context() — assemble prompt
                                      ├─ _normalize_retrieval_scores() — map scores
                                      └─ _build_sources() — structure output
```

## Tech Stack

| Component | Library |
|-----------|---------|
| UI | Streamlit 1.35 |
| PDF parsing | PyMuPDF |
| DOCX parsing | python-docx |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Vector search | FAISS (faiss-cpu) |
| Keyword search | rank-bm25 (BM25Okapi) |
| LLM | Groq (`llama-3.3-70b-versatile`) |

## Architecture Overview

```
User uploads documents
        ↓
document_loader.py  — parse PDF / DOCX / MD / TXT into {text, source, page} dicts
        ↓
chunker.py          — sliding-window split (1000 chars, 100 overlap) into chunks
        ↓
embeddings.py       — encode chunks with sentence-transformers (all-MiniLM-L6-v2)
        ↓
vector_store.py     — store embeddings in FAISS IndexFlatL2 + BM25Okapi (both in-memory)
        ↓
User asks a question  +  selects retrieval mode  +  selects role
        ↓
vector_store.py     — retrieve top-5 chunks via selected mode:
                        • Semantic  → FAISS dense vector search
                        • Keyword   → BM25 term-frequency search
                        • Hybrid    → Reciprocal Rank Fusion of both
                      (multi-doc: search_diverse ensures per-source representation)
        ↓
qa_chain.py         — build prompt with retrieved context + role-specific system prompt,
                      call Groq LLM (llama-3.3-70b-versatile, temp=0.2, max 1024 tokens)
        ↓
app.py              — render answer + citations + query match score + chunk preview
```

## Code Documentation & Developer Guide

The codebase is extensively documented with detailed explanations of design decisions, algorithms, and implementation details. Each module is organized into clearly numbered sections with comprehensive docstrings.

### Module-by-Module Improvements

#### **1. document_loader.py** — Content-Based File Detection
**Key improvements:**
- **Magic-byte detection** — File type determined by content signature, not extension
  - PDF: Checks for `%PDF` header (ISO 32000 standard)
  - DOCX: Checks for ZIP magic bytes (`PK\x03\x04`) + `.docx` extension as tiebreaker
  - Text/Markdown: UTF-8 decoding with tolerance for boundary misalignment
- **UTF-8 boundary tolerance** — Handles multi-byte Unicode characters correctly
  - Previously failed on files like `KB_v1.1.md` when UTF-8 sequences were split at the 512-byte boundary
  - Uses `errors="replace"` instead of strict decoding to handle edge cases
- **Per-format loaders** — Each format handled with appropriate library:
  - PDF: PyMuPDF (one dict per page)
  - DOCX: python-docx (whole document as page 1, since DOCX has no page model)
  - TXT/MD: Plain read (whole document as page 1)
- **Empty file handling** — Skips empty documents to avoid wasting embedding space
- **Two entry points** — Supports both disk files (`load_document()`) and Streamlit uploads (`load_from_bytes()`)

#### **2. chunker.py** — Intelligent Text Splitting
**Key improvements:**
- **Sliding-window strategy** — 1000 characters per chunk, 100 character overlap (10%)
  - 1000 chars ≈ 150–200 words, fits within `all-MiniLM-L6-v2`'s 256-token context window
  - 10% overlap prevents sentences from being split and lost at boundaries
  - Changed from 20% overlap to reduce redundant indexing while maintaining coverage
- **Per-page chunking** — Chunks never cross page boundaries, preserving accurate page attribution
- **Unique chunk IDs** — Generated as `filename__p{page}__c{index}` for deduplication and traceability
- **Whitespace handling** — Skips empty chunks that would otherwise clutter the index

#### **3. embeddings.py** — Efficient Model Caching
**Key improvements:**
- **Module-level singleton pattern** — Model loads once per process, not on every call
  - Loading `all-MiniLM-L6-v2` takes 1–2 seconds; caching avoids this overhead during indexing
  - Works outside Streamlit (tests, CLI scripts) without `@st.cache_resource`
- **Lazy loading** — Model only downloads/loads on first `embed_texts()` call
- **Type safety** — Always casts embeddings to `float32` for FAISS compatibility
  - Platform differences (Windows/Linux) sometimes return `float64`; casting prevents silent failures

#### **4. vector_store.py** — Four Retrieval Modes
**Key improvements:**
- **Semantic search** — FAISS IndexFlatL2 with exact L2 distance (no approximation)
- **Keyword search** — BM25Okapi ranking with simple whitespace tokenization
- **Hybrid search** — Reciprocal Rank Fusion (RRF) combining both rankings
  - K_RRF=60 (standard from Cormack et al. 2009 paper)
  - No score normalization needed (rank-based fusion handles different scales)
  - Chunks missing from one method get penalty rank but still participate
- **Diverse search** — Per-source top-k retrieval for multi-document support
  - Prevents large documents from dominating results
  - Interleaves results round-robin to ensure every source is represented
  - Automatically selected when multiple documents are indexed

#### **5. qa_chain.py** — Refactored RAG Pipeline
**Key improvements:**
- **Modular helper functions** for testability and clarity:
  - `_retrieve_chunks()` — Dispatches to appropriate search method
  - `_build_context()` — Assembles chunks into prompt, respecting 12k character limit
  - `_call_groq()` — LLM inference with configurable system prompt
  - `_normalize_retrieval_scores()` — Maps L2 distances to 50–90% confidence range
  - `_build_sources()` — Deduplicates by `chunk_id`, structures final output
- **Score normalization strategy** — Maps to 50–90% range (not 0–100%)
  - Even worst-ranked chunks had some relevance (they were selected by retrieval)
  - Shows 0% would be misleading; 50% is the "least relevant but still included" baseline
- **L2 distance handling** — Inverts L2 distances (lower = better) correctly
- **Role-based system prompts** — Three prompts (General, PM, Sales) framed differently
  - All three explicitly forbid hallucination outside the context

#### **6. app.py** — Enhanced UI with Confidence Badges
**Key improvements:**
- **Confidence badge system** — Emoji-based visual feedback
  - 🟢 Green (≥75%) — Strong match
  - 🟡 Yellow (60–75%) — Moderate match
  - 🔴 Red (<60%) — Weakest in this retrieved set
- **Detailed retrieval mode labels** — Explains what each mode actually does
  - Semantic = meaning-based (FAISS is just the implementation)
  - Keyword = term-frequency (BM25Okapi tokenization)
  - Hybrid = fused rankings (RRF algorithm)
- **Improved documentation** — Detailed inline comments on architecture choices

### Error Handling & Resilience

| Issue | Solution | Benefit |
|-------|----------|---------|
| Mislabeled files | Magic-byte detection (content-first) | Renamed `.pdf` → `.txt` still works |
| UTF-8 boundary cuts | Tolerance mode (`errors="replace"`) | Handles multi-byte character splits |
| Missing scores | Fallback values (50–75%) | No crashes; graceful degradation |
| Format ambiguity | Extension as tiebreaker (ZIP→DOCX check) | Distinguishes DOCX from XLSX/PPTX |
| Empty documents | Skip during loading/chunking | No wasted embeddings |
| Low confidence chunks | Minimum 50% score baseline | Honest about retrieval quality |
| Missing chunks in fusion | RRF penalty ranks | Both methods still influence hybrid results |

### Performance Characteristics

| Component | Characteristics | Trade-off |
|-----------|-----------------|-----------|
| **Model caching** | 1–2s load on first call, then <1ms per 100 chunks | Balances startup latency with throughput |
| **FAISS IndexFlatL2** | O(n) per query, ~5–50ms for 10k chunks | Exact results vs. approximate indexes |
| **BM25 scoring** | Full corpus score each query (~1–5ms) | Flexibility for diverse queries |
| **Diverse search** | 4x over-fetch then bucketing | Ensures multi-doc representation |
| **Context limit** | 12,000 chars (~3,000 tokens) | Stays under LLaMA's 8k window safely |
| **Chunk overlap** | 10% (100 chars) | Boundary coverage vs. redundancy |

## Known Limitations

- **In-memory index only** — the FAISS and BM25 indices are rebuilt on every upload and lost on page refresh or server restart. There is no persistence between sessions.
- **Keyword search limitations** — BM25 requires exact token matches; stemming and synonyms are not handled.
- **Single-page DOCX** — Word documents are treated as one page regardless of length, so page citations are always "page 1" for DOCX files.
- **Context window cap** — the prompt is truncated at 12 000 characters of context, so very long documents may have relevant sections silently excluded.
- **No conversation memory** — each question is answered independently; the LLM has no memory of previous turns in the chat.
- **API key required** — the app depends on the Groq cloud API; it cannot run fully offline.
- **Query match score is relative** — the displayed score shows how well a source matched *compared to other retrieved chunks*, not an absolute measure of answer correctness.

## Design Trade-offs

| Decision | Choice made | Alternative considered | Reason |
|---|---|---|---|
| **Vector store** | FAISS (in-memory) | Chroma / Pinecone (persistent) | Zero infrastructure, instant setup; persistence not required for this scope |
| **Embedding model** | `all-MiniLM-L6-v2` (local) | OpenAI `text-embedding-ada-002` (API) | Runs offline, no cost per query, fast enough for small doc sets |
| **LLM** | Groq `llama-3.3-70b-versatile` | OpenAI GPT-4o | Groq offers free tier with very low latency; GPT-4o adds cost and latency |
| **Chunking** | Character sliding-window (1000 char / 100 overlap) | Sentence-aware / recursive splitter | Simple and predictable; sentence splitters add complexity for marginal gain at this scale |
| **Multi-doc retrieval** | `search_diverse` (top-k per source) | Plain top-k across all sources | Prevents one large document from dominating results and silencing smaller docs |
| **UI framework** | Streamlit | FastAPI + React | Streamlit ships a full chat UI in ~200 lines; React adds weeks of frontend work |
| **Hybrid retrieval** | RRF (Reciprocal Rank Fusion) | Score normalisation + weighted sum | RRF is rank-based so no score normalisation needed across different scales |
| **Confidence score** | Query match (retrieval similarity) | LLM self-rating (extra API call) | Avoids a second LLM call per query; score is honest about what it measures |

### Scaling to 100 000 users

The prototype is intentionally simple. The table below shows what each component would need to change to support production-scale traffic.

| Component | Prototype (now) | Production at 100k users |
|---|---|---|
| **Vector store** | FAISS in-memory, rebuilt per upload, lost on restart | Hosted vector DB (Pinecone / Weaviate / Qdrant) — persistent, multi-tenant, horizontally scalable |
| **Embedding** | `all-MiniLM-L6-v2` loaded in-process on app server | Dedicated embedding microservice (GPU-backed) or managed API (OpenAI / Cohere) with batching + caching |
| **LLM inference** | Single Groq API key, synchronous call | Load-balanced API key pool, async task queue (Celery + Redis), or self-hosted vLLM cluster for cost control |
| **Document indexing** | Blocking — indexing happens in the request thread, freezes the UI | Async pipeline: upload → S3 → Celery worker indexes in background → notifies UI via webhook/polling |
| **File storage** | Temp files on local disk, deleted after indexing | Object storage (S3 / GCS) for raw uploads; allows re-indexing, audit, multi-region access |
| **Session state** | Streamlit in-memory session (lost on server restart) | Redis-backed sessions — survives restarts, shared across multiple app replicas |
| **App server** | Single Streamlit process on one EC2 instance | Containerised (Docker) + orchestrated (ECS / Kubernetes) behind an ALB; auto-scales on CPU/request metrics |
| **Authentication** | None — anyone with the URL can use it | OAuth 2.0 / SSO (Google, GitHub) with per-user document namespacing in the vector DB |
| **Rate limiting** | None | API Gateway or Nginx rate limiting; per-user quotas to prevent abuse and control LLM costs |
| **Observability** | Print logs to stdout | Structured logging (CloudWatch / Datadog), request tracing, LLM cost dashboard, uptime alerting |

### Extending the Codebase

**Adding a new file format:**
1. Implement a parser function in `document_loader.py` returning `List[Dict[str, Any]]` with keys `text`, `source`, `page`
2. Update `_detect_type_from_bytes()` to recognize the file's magic bytes
3. Add a parse function and reference it in `load_from_bytes()` or `load_from_path()`

**Adding a new retrieval mode:**
1. Add a `search_*()` method to `VectorStore`
2. Update `_retrieve_chunks()` in `qa_chain.py` to dispatch to the new method
3. Reference it in `app.py` sidebar selector

**Adding a new role prompt:**
1. Add a new key-value pair to `SYSTEM_PROMPTS` dict in `qa_chain.py`
2. Update `app.py` sidebar selector to include it

## Deployment (EC2)

> Tested on **Amazon Linux 2023**, Python 3.11, port 8501.

### Quickest: Streamlit Cloud (Free)

Deploy with zero infrastructure in ~2 minutes:

1. **Push to GitHub** — Commit your code to a public GitHub repo
2. **Connect to Streamlit Cloud** — Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub
3. **Deploy** — Select your repo, specify `app.py` as the main file, click Deploy
4. **Add secrets** — In the app settings, add `GROQ_API_KEY=your_key_here` under "Secrets"
5. **Done** — Your app has a public URL instantly

**Limitations:**
- Memory: ~1 GB RAM (sufficient for typical usage)
- Index persistence: Lost on app restart (already a known limitation)
- Execution timeout: 30 minutes per session (fine for interactive Q&A)
- Free tier may have rate limits during peak traffic

**Best for:** Prototyping, demos, small teams, personal projects

---

## Deployment (EC2)

### Instance requirements

- **AMI**: Amazon Linux 2023
- **Instance type**: `t2.small` (2 GB RAM) — tested and working with 30 GB storage
- **Storage**: 30 GB (needed for `sentence-transformers` model ~500 MB + OS + packages)
- **Security Group inbound rules**:

  | Type | Port | Source |
  |------|------|--------|
  | SSH | 22 | Your IP |
  | Custom TCP | 8501 | 0.0.0.0/0 |

### Connect

```bash
chmod 400 your-key.pem
ssh -i your-key.pem ec2-user@<YOUR_EC2_IP>
```

### Full setup (copy-paste)

```bash
# System dependencies
sudo dnf update -y
sudo dnf install python3.11 python3.11-pip python3.11-devel git -y

# Virtual environment
python3.11 -m venv /home/ec2-user/venv
source /home/ec2-user/venv/bin/activate
pip install --upgrade pip

# Clone and install
cd /home/ec2-user
git clone <your-repo-url> ai-doc-assistant
cd ai-doc-assistant
pip install -r requirements.txt

# Set API key
echo "GROQ_API_KEY=<your_key_here>" > .env

# Start the app (background)
nohup streamlit run app.py --server.port 8501 --server.address 0.0.0.0 \
  &> /home/ec2-user/streamlit.log &

echo "Done. Open http://$(curl -s ifconfig.me):8501"
```

### Quick restart script

```bash
#!/bin/bash
# Save as ~/restart_app.sh then: chmod +x ~/restart_app.sh
source /home/ec2-user/venv/bin/activate
pkill -f streamlit
sleep 2
nohup streamlit run /home/ec2-user/ai-doc-assistant/app.py \
  --server.port 8501 --server.address 0.0.0.0 \
  &> /home/ec2-user/streamlit.log &
echo "Restarted. Open http://$(curl -s ifconfig.me):8501"
```

### Known deployment issues

**`TypeError: Client.__init__() got an unexpected keyword argument 'proxies'`**
`httpx >= 0.28.0` removed a parameter used internally by the Groq SDK. Fixed by pinning `httpx<0.28.0` — already included in `requirements.txt`.

**`ModuleNotFoundError: No module named 'dotenv'`**
Run `pip install python-dotenv` (not `dotenv`).

**App not accessible in browser**
Confirm port 8501 is open in your Security Group and use `http://` not `https://`.

**App crashes / out of memory**
`t2.micro` (1 GB RAM) is not enough. `t2.small` (2 GB RAM) with 30 GB storage works fine.

## License

MIT
