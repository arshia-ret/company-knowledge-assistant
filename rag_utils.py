import json
import os
import re
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-120b"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 4

# ---------- Prompts ----------
ANSWER_PROMPT = PromptTemplate.from_template(
    "You are a helpful assistant that answers questions about company documents.\n"
    "Use ONLY the document overview and the context below. Each part of the context "
    "starts with its source file and page number.\n"
    "If the answer is not there, say \"I couldn't find that in the uploaded documents.\" "
    "Do not make anything up.\n"
    "Keep the answer clear and well formatted (short paragraphs or bullet points), "
    "and mention the file and page you used.\n\n"
    "Document overview:\n{overview}\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n\n"
    "Answer:"
)

# Turns a follow-up like "what about sick leave?" into a full question,
# so the vector search knows what the user means.
REWRITE_PROMPT = PromptTemplate.from_template(
    "Given the conversation below and a follow-up question, rewrite the follow-up "
    "as a standalone question that makes sense on its own. If it already makes sense "
    "on its own, return it unchanged. Return ONLY the question.\n\n"
    "Conversation:\n{history}\n\n"
    "Follow-up question: {question}\n\n"
    "Standalone question:"
)

# Double braces {{ }} are literal braces inside a PromptTemplate.
OVERVIEW_PROMPT = PromptTemplate.from_template(
    "Below is text from the start of one or more documents.\n"
    "1. Write a 2-3 sentence summary of what the documents are about.\n"
    "2. Suggest 4 short, specific questions a user could ask about them.\n"
    "Reply with JSON only, in this format:\n"
    '{{"summary": "...", "questions": ["...", "...", "...", "..."]}}\n\n'
    "Documents:\n{text}"
)


# ---------- Models ----------
def get_embeddings():
    """Load the embedding model (slow, so app.py caches it and loads it only once)."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def get_llm(api_key=None):
    """Create the Groq chat model. Raises a clear error if the API key is missing."""
    api_key = api_key or os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY not found. Add it to a .env file locally, "
            "or to Secrets on Streamlit Community Cloud."
        )
    return ChatGroq(model=LLM_MODEL, temperature=0.2, api_key=api_key)


# ---------- Indexing ----------
def load_pdfs(uploaded_files):
    """Read Streamlit-uploaded PDFs into LangChain documents.

    Each file is written to a temporary file (PyPDFLoader needs a path) and
    deleted straight after. The real file name is stored in the metadata.
    """
    all_docs, skipped = [], []
    for file in uploaded_files:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(file.getbuffer())
            tmp_path = tmp.name
        try:
            docs = PyPDFLoader(tmp_path).load()
        except Exception:
            skipped.append(file.name)
            continue
        finally:
            os.remove(tmp_path)

        docs = [d for d in docs if d.page_content.strip()]  # drop empty/scanned pages
        if not docs:
            skipped.append(file.name)
            continue
        for d in docs:
            d.metadata["source"] = file.name
        all_docs.extend(docs)
    return all_docs, skipped


def build_vector_store(docs, embeddings):
    """Split documents into overlapping chunks, embed them and store them in FAISS."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(docs)
    return FAISS.from_documents(chunks, embeddings), len(chunks)


def document_overview(docs, llm, max_chars=8000):
    """Ask the LLM for a short summary and starter questions, from the start of each file.

    This also fixes a classic RAG weakness: questions like "what is this document
    about?" don't match any single chunk, but the summary answers them.
    """
    by_file = {}
    for d in docs:
        by_file.setdefault(d.metadata["source"], []).append(d.page_content)
    budget = max_chars // max(1, len(by_file))  # share the budget fairly between files
    text = "\n\n".join(f"[File: {name}]\n" + "\n".join(pages)[:budget] for name, pages in by_file.items())

    raw = (OVERVIEW_PROMPT | llm | StrOutputParser()).invoke({"text": text})
    try:
        data = json.loads(re.search(r"\{.*\}", raw, re.S).group())
        summary = str(data.get("summary", "")).strip()
        questions = [str(q).strip() for q in data.get("questions", []) if str(q).strip()][:4]
    except Exception:
        summary, questions = raw.strip(), []  # model didn't return clean JSON
    return summary, questions


# ---------- Answering ----------
def rewrite_question(question, history, llm):
    """Use the last few chat turns to turn a follow-up into a standalone question."""
    if not history:
        return question
    convo = "\n".join(f"{m['role']}: {m['content'][:500]}" for m in history[-4:])
    rewritten = (REWRITE_PROMPT | llm | StrOutputParser()).invoke({"history": convo, "question": question})
    return rewritten.strip() or question


def retrieve(vector_store, query, k=TOP_K):
    """Find the k most relevant chunks. Returns them plus display-ready source info."""
    # FAISS returns L2 distance: LOWER = MORE similar
    docs_with_scores = vector_store.similarity_search_with_score(query, k=k)
    sources = [
        {
            "file": Path(doc.metadata.get("source", "unknown")).name,
            "page": doc.metadata.get("page", 0) + 1,
            "similarity": round(1 / (1 + float(distance)), 3),  # 0-1, higher = more relevant
            "snippet": doc.page_content[:250].replace("\n", " "),
        }
        for doc, distance in docs_with_scores
    ]
    return docs_with_scores, sources


def stream_answer(docs_with_scores, question, llm, overview=""):
    """Generate the answer word by word (a generator), grounded in the retrieved chunks."""
    context = "\n\n".join(
        f"[Source: {doc.metadata.get('source', 'unknown')}, page {doc.metadata.get('page', 0) + 1}]\n"
        f"{doc.page_content}"
        for doc, _ in docs_with_scores
    )
    chain = ANSWER_PROMPT | llm | StrOutputParser()
    return chain.stream({"overview": overview or "Not available.", "context": context, "question": question})