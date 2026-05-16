"""
app.py
------
Streamlit Document Q&A application.

Layout
------
Sidebar
  ├── File uploader (PDF / DOCX / MD / TXT)
  ├── Groq API key input (prefilled from env)
  └── "Build Index" button + status

Main area
  ├── Chat history (user + assistant turns)
  ├── Text input for questions
  └── Expandable "Sources" section per answer
"""

import os
import sys

import streamlit as st
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Path fix so `src` package resolves when run from project root
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(__file__))

from src.document_loader import load_from_bytes
from src.chunker import chunk_documents
from src.vector_store import VectorStore
from src.qa_chain import answer_question

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _confidence_badge(confidence: float) -> str:
    """Return an emoji label for a 0–100 query match score.

    Scores are relative within the retrieved set: best chunk → ~90%, worst → ~50%.
    """
    if confidence >= 75:
        return f"🟢 {confidence:.1f}%"
    elif confidence >= 60:
        return f"🟡 {confidence:.1f}%"
    else:
        return f"🔴 {confidence:.1f}%"

# ---------------------------------------------------------------------------
# Load environment variables from .env (if present)
# ---------------------------------------------------------------------------
load_dotenv()

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Document Q&A",
    page_icon="📄",
    layout="wide",
)

# Hide Streamlit's default Print and Rerun menu options
st.markdown(
    """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history: list = []       # [{"role": "user"|"assistant", "content": str, "sources": list}]

if "vector_store" not in st.session_state:
    st.session_state.vector_store: VectorStore | None = None

if "index_info" not in st.session_state:
    st.session_state.index_info: str = ""


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("📄 Document Q&A")
    st.markdown("Upload documents, build the index, then ask questions.")

    # --- Groq API key (read from environment only) ---
    groq_api_key = os.environ.get("GROQ_API_KEY", "")

    st.divider()

    # --- File uploader ---
    uploaded_files = st.file_uploader(
        "Upload Documents",
        type=["pdf", "docx", "md", "txt"],
        accept_multiple_files=True,
        help="Supported formats: PDF, DOCX, Markdown, plain text",
    )

    # --- Build index button ---
    build_clicked = st.button("\U0001F4DA Analyze Documents", use_container_width=True, type="primary")

    if build_clicked:
        if not uploaded_files:
            st.warning("Please upload at least one file first.")
        else:
            with st.spinner("Loading and chunking documents…"):
                all_pages = []
                failed = []
                for uf in uploaded_files:
                    try:
                        pages = load_from_bytes(uf.read(), uf.name)
                        all_pages.extend(pages)
                    except Exception as exc:
                        failed.append(f"{uf.name}: {exc}")

                if failed:
                    st.error("Failed to load:\n" + "\n".join(failed))

                chunks = chunk_documents(all_pages)

            if chunks:
                with st.spinner(f"Embedding {len(chunks)} chunks…"):
                    store = VectorStore()
                    store.build(chunks)
                    st.session_state.vector_store = store
                    st.session_state.index_info = (
                        f"{len(uploaded_files)} file(s) · {len(all_pages)} page(s) · {len(chunks)} chunks"
                    )
                    st.session_state.chat_history = []   # reset chat on new index
                st.success("Index built successfully!")
            else:
                st.error("No text could be extracted from the uploaded files.")

    # --- Index status ---
    if st.session_state.index_info:
        st.info(f"**Active index:** {st.session_state.index_info}")

    st.divider()

    # --- Retrieval mode ---
    st.subheader("⚙️ Settings")
    retrieval_mode = st.radio(
        "Retrieval Algorithm",
        options=["semantic", "keyword", "hybrid"],
        format_func=lambda x: {"semantic": "🔍 Semantic", "keyword": "🔑 Keyword (BM25)", "hybrid": "⚡ Hybrid (RRF)"}[x],
        help="Semantic: dense vector search  |  Keyword: BM25 term matching  |  Hybrid: fuses both via RRF",
        horizontal=True,
    )

    # --- Role selector ---
    role = st.selectbox(
        "Answer Style",
        options=["general", "pm", "sales"],
        format_func=lambda x: {"general": "💬 General", "pm": "📋 Product Manager", "sales": "💼 Sales"}[x],
        help="Tailors the LLM's answer framing to your role",
    )

    st.divider()
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()


# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------
st.header("💬 Chat with your Documents")

# --- Display chat history ---
for turn_idx, turn in enumerate(st.session_state.chat_history):
    turn_role = turn["role"]
    content = turn["content"]
    sources = turn.get("sources", [])

    with st.chat_message(turn_role):
        st.markdown(content)
        if turn_role == "assistant" and turn.get("retrieval_mode"):
            mode_label = {"semantic": "🔍 Semantic", "keyword": "🔑 Keyword", "hybrid": "⚡ Hybrid"}.get(turn["retrieval_mode"], turn["retrieval_mode"])
            st.caption(f"Retrieved via {mode_label}")
        if sources:
            confidence = turn.get("confidence")
            label = f"📚 Sources ({len(sources)})"
            if confidence is not None:
                label += f"  ·  {_confidence_badge(confidence)}"
            with st.expander(label):
                if confidence is not None:
                    st.progress(int(confidence), text=f"Query match: **{confidence:.1f}%**")
                    st.caption("ℹ️ How closely this source's content matched your query, relative to the other retrieved chunks.")
                for src_idx, src in enumerate(sources):
                    src_conf = src.get("confidence")
                    conf_str = f"  `{src_conf:.1f}%`" if src_conf is not None else ""
                    st.markdown(f"- **{src['source']}** — page {src['page']}{conf_str}")
                    if src.get("chunk_text"):
                        st.text_area("📄 Matched text", src["chunk_text"], height=120, disabled=True, label_visibility="visible", key=f"hist_{turn_idx}_{src_idx}")

# --- Question input ---
question = st.chat_input("Ask a question about your documents…")

if question:
    # Validate preconditions
    if st.session_state.vector_store is None:
        st.warning("Please upload documents and click **Analyze Documents** first.")
        st.stop()

    if not groq_api_key:
        st.warning("Please enter your Groq API key in the sidebar.")
        st.stop()

    # Append user turn
    st.session_state.chat_history.append({"role": "user", "content": question, "sources": []})

    with st.chat_message("user"):
        st.markdown(question)

    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            result = answer_question(
                question=question,
                store=st.session_state.vector_store,
                groq_api_key=groq_api_key,
                retrieval_mode=retrieval_mode,
                role=role,
            )

        answer = result["answer"]
        sources = result["sources"]
        confidence = result.get("confidence")
        used_mode = result.get("retrieval_mode", retrieval_mode)

        st.markdown(answer)
        mode_label = {"semantic": "🔍 Semantic", "keyword": "🔑 Keyword", "hybrid": "⚡ Hybrid"}.get(used_mode, used_mode)
        st.caption(f"Retrieved via {mode_label}")
        if sources:
            label = f"📚 Sources ({len(sources)})"
            if confidence is not None:
                label += f"  ·  {_confidence_badge(confidence)}"
            with st.expander(label):
                if confidence is not None:
                    st.progress(int(confidence), text=f"Query match: **{confidence:.1f}%**")
                    st.caption("ℹ️ How closely this source's content matched your query, relative to the other retrieved chunks.")
                for src_idx, src in enumerate(sources):
                    src_conf = src.get("confidence")
                    conf_str = f"  `{src_conf:.1f}%`" if src_conf is not None else ""
                    st.markdown(f"- **{src['source']}** — page {src['page']}{conf_str}")
                    if src.get("chunk_text"):
                        st.text_area("📄 Matched text", src["chunk_text"], height=120, disabled=True, label_visibility="visible", key=f"live_{src_idx}")

    # Append assistant turn
    st.session_state.chat_history.append(
        {"role": "assistant", "content": answer, "sources": sources, "confidence": confidence, "retrieval_mode": used_mode}
    )
