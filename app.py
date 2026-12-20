import html
import os
from datetime import datetime

import streamlit as st

from rag_utils import (
    TOP_K,
    build_vector_store,
    document_overview,
    get_embeddings,
    get_llm,
    load_pdfs,
    retrieve,
    rewrite_question,
    stream_answer,
)

st.set_page_config(page_title="Company Knowledge Assistant", page_icon="🤖", layout="wide")

USER_AVATAR = "🧑‍💼"
BOT_AVATAR = "🤖"

# ---------- Styling ----------
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1100px;}
    .hero {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 55%, #db2777 100%);
        padding: 1.6rem 2rem; border-radius: 18px; margin-bottom: 1.2rem;
        box-shadow: 0 10px 30px rgba(79, 70, 229, 0.25);
    }
    .hero h1 {color: #fff; margin: 0; font-size: 2rem; font-weight: 800;}
    .hero p {color: rgba(255,255,255,0.9); margin: 0.35rem 0 0; font-size: 1rem;}
    .step-card {
        border: 1px solid rgba(128,128,128,0.2); border-radius: 14px;
        padding: 1.1rem; text-align: center; height: 100%;
    }
    .step-card .num {
        display: inline-block; width: 34px; height: 34px; line-height: 34px; border-radius: 50%;
        background: #eef2ff; color: #4f46e5; font-weight: 800; margin-bottom: 0.4rem;
    }
    .step-card h4 {margin: 0.2rem 0;}
    .step-card p {opacity: 0.75; font-size: 0.9rem; margin: 0;}
    .summary-card {
        background: linear-gradient(135deg, rgba(79,70,229,0.08), rgba(219,39,119,0.06));
        border: 1px solid rgba(79,70,229,0.2); border-radius: 14px;
        padding: 1rem 1.2rem; margin-bottom: 1rem;
    }
    .summary-card .label {font-weight: 700; color: #4f46e5; font-size: 0.85rem;
        text-transform: uppercase; letter-spacing: 0.05em;}
    .source-card {
        border: 1px solid rgba(128,128,128,0.2); border-left: 4px solid #6366f1;
        border-radius: 10px; padding: 0.6rem 0.8rem; margin-bottom: 0.5rem;
    }
    .badge {
        display: inline-block; background: #eef2ff; color: #4338ca; border-radius: 999px;
        padding: 2px 10px; font-size: 0.75rem; font-weight: 600; margin-right: 6px;
    }
    .badge.green {background: #ecfdf5; color: #047857;}
    .snippet {opacity: 0.75; font-size: 0.85rem; margin-top: 0.35rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- Cached resources ----------
@st.cache_resource(show_spinner="Loading embedding model (first run only)...")
def cached_embeddings():
    return get_embeddings()


@st.cache_resource
def cached_llm():
    key = None
    try:
        key = st.secrets.get("GROQ_API_KEY")  # Streamlit Cloud
    except Exception:
        pass
    return get_llm(key or os.getenv("GROQ_API_KEY"))  # local .env


# ---------- Helpers ----------
def show_sources(sources):
    with st.expander(f"📄 Sources ({len(sources)})"):
        for src in sources:
            # html.escape: PDF text is shown as plain text, never run as HTML
            st.markdown(
                f"""<div class="source-card">
                    <span class="badge">{html.escape(src['file'])}</span>
                    <span class="badge">Page {src['page']}</span>
                    <span class="badge green">Similarity {src['similarity']}</span>
                    <div class="snippet">{html.escape(src['snippet'])}...</div>
                </div>""",
                unsafe_allow_html=True,
            )


def chat_as_markdown(messages):
    lines = [f"# Chat export — {datetime.now():%d %b %Y, %H:%M}\n"]
    for m in messages:
        who = "You" if m["role"] == "user" else "Assistant"
        lines.append(f"**{who}:** {m['content']}\n")
        for s in m.get("sources", []):
            lines.append(f"- _{s['file']}, page {s['page']}_")
        lines.append("")
    return "\n".join(lines)


# ---------- Session state ----------
defaults = {"messages": [], "overview": "", "suggestions": [], "stats": None}
for key, value in defaults.items():
    st.session_state.setdefault(key, value)

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 📁 Your documents")
    uploaded_files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)

    if st.button("⚡ Process documents", type="primary", disabled=not uploaded_files, width="stretch"):
        with st.status("Processing documents...", expanded=True) as status:
            st.write("📖 Reading PDFs...")
            docs, skipped = load_pdfs(uploaded_files)
            if not docs:
                status.update(label="No readable text found", state="error")
                st.stop()

            st.write("✂️ Splitting into chunks and creating embeddings...")
            vector_store, n_chunks = build_vector_store(docs, cached_embeddings())

            st.write("📝 Writing a summary and suggested questions...")
            try:
                overview, suggestions = document_overview(docs, cached_llm())
            except Exception:
                overview, suggestions = "", []  # the app still works without them

            st.session_state.update(
                vector_store=vector_store,
                processed_files=sorted({d.metadata["source"] for d in docs}),
                overview=overview,
                suggestions=suggestions,
                stats={"files": len({d.metadata["source"] for d in docs}), "pages": len(docs), "chunks": n_chunks},
                messages=[],
            )
            status.update(label="Documents ready!", state="complete", expanded=False)
        if skipped:
            st.warning("Skipped (no text or unreadable): " + ", ".join(skipped))

    if st.session_state.stats:
        c1, c2, c3 = st.columns(3)
        c1.metric("Files", st.session_state.stats["files"])
        c2.metric("Pages", st.session_state.stats["pages"])
        c3.metric("Chunks", st.session_state.stats["chunks"])
        for name in st.session_state.processed_files:
            st.caption(f"📄 {name}")

    st.divider()
    with st.expander("⚙️ Settings"):
        top_k = st.slider("Sources per answer", 2, 8, TOP_K,
                          help="How many chunks are retrieved for each question.")
        use_memory = st.toggle("Remember conversation", value=True,
                               help="Lets you ask follow-ups like 'what about sick leave?'")

    col1, col2 = st.columns(2)
    col1.download_button("⬇️ Export", data=chat_as_markdown(st.session_state.messages),
                         file_name="chat.md", mime="text/markdown",
                         disabled=not st.session_state.messages, width="stretch")
    if col2.button("🗑️ Clear", disabled=not st.session_state.messages, width="stretch"):
        st.session_state.messages = []
        st.rerun()

# ---------- Header ----------
st.markdown(
    """<div class="hero">
        <h1>🤖 Company Knowledge Assistant</h1>
        <p>Ask questions about your company documents in plain language. Every answer cites the file and page.</p>
    </div>""",
    unsafe_allow_html=True,
)

ready = "vector_store" in st.session_state
pending = st.session_state.pop("pending_question", None)  # set by a suggestion button

# ---------- Empty state: how it works ----------
if not ready:
    steps = [
        ("1", "Upload", "Add one or more PDFs in the sidebar: policies, handbooks, guides."),
        ("2", "Process", "The app splits them into chunks and builds a searchable index."),
        ("3", "Ask", "Ask anything. Answers come with the exact file and page."),
    ]
    for col, (num, title, text) in zip(st.columns(3), steps):
        col.markdown(
            f'<div class="step-card"><div class="num">{num}</div><h4>{title}</h4><p>{text}</p></div>',
            unsafe_allow_html=True,
        )

# ---------- Summary + suggested questions ----------
if ready and st.session_state.overview:
    st.markdown(
        f'<div class="summary-card"><div class="label">📝 Document summary</div>'
        f"{html.escape(st.session_state.overview)}</div>",
        unsafe_allow_html=True,
    )

if ready and st.session_state.suggestions and not st.session_state.messages and not pending:
    st.markdown("**💡 Try asking:**")
    cols = st.columns(2)
    for i, q in enumerate(st.session_state.suggestions):
        if cols[i % 2].button(q, key=f"suggest_{i}", width="stretch"):
            st.session_state.pending_question = q
            st.rerun()

# ---------- Chat history ----------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar=USER_AVATAR if msg["role"] == "user" else BOT_AVATAR):
        st.markdown(msg["content"])
        if msg.get("sources"):
            show_sources(msg["sources"])

# ---------- New question ----------
typed = st.chat_input("Ask a question about your documents..." if ready else "Upload and process documents first",
                      disabled=not ready)
user_question = typed or pending

if user_question and ready:
    history = list(st.session_state.messages)  # turns before this question
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(user_question)
    st.session_state.messages.append({"role": "user", "content": user_question})

    with st.chat_message("assistant", avatar=BOT_AVATAR):
        try:
            llm = cached_llm()
            with st.spinner("Searching your documents..."):
                search_q = rewrite_question(user_question, history, llm) if use_memory else user_question
                docs_with_scores, sources = retrieve(st.session_state.vector_store, search_q, k=top_k)
            answer = st.write_stream(stream_answer(docs_with_scores, search_q, llm, st.session_state.overview))
        except Exception as e:
            answer, sources = f"Sorry, something went wrong: {e}", []
            st.error(answer)
        if sources:
            show_sources(sources)
    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})