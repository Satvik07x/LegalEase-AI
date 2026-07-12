"""
RAG (Retrieval-Augmented Generation) module for LegalEase — v2.

Upgrades over v1:
  - Uses LangChain's RecursiveCharacterTextSplitter instead of a hand-rolled
    chunker (proper separator hierarchy: paragraphs -> sentences -> words).
  - Uses LangChain's Chroma wrapper + HuggingFaceEmbeddings instead of talking
    to chromadb directly, so the vector store plugs straight into LangGraph /
    LangChain retrievers used by agentic_rag.py.
  - Exposes an MMR (Maximal Marginal Relevance) retriever in addition to plain
    similarity search, which reduces near-duplicate chunks in the retrieved
    context — matters a lot for legal docs where the same clause language
    repeats across sections.
"""

import hashlib

import streamlit as st

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter  # type: ignore

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings  # type: ignore
from langchain_chroma import Chroma
from langchain_core.documents import Document

CHUNK_SIZE = 500
CHUNK_OVERLAP = 80  # slightly higher than v1's 50 -> less context loss at chunk boundaries


@st.cache_resource(show_spinner=False)
def _load_embeddings():
    """Load and cache the HuggingFace embedding model (same underlying model as v1)."""
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def _get_splitter():
    """
    RecursiveCharacterTextSplitter tries to split on paragraph breaks first,
    then sentences, then words -- only falling back to a hard character cut
    as a last resort. This keeps legal clauses (which are often one long
    sentence) intact far more often than the old fixed-window splitter.
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def chunk_text_for_rag(text):
    """Split raw document text into LangChain Document chunks."""
    if not text or not text.strip():
        return []
    splitter = _get_splitter()
    return splitter.create_documents([text])


def build_vector_store(text):
    """
    Chunk the document text and build a Chroma vector store over it.

    Returns:
        (vectorstore, chunk_texts) -- vectorstore is a langchain_chroma.Chroma
        instance (None if the document produced no chunks); chunk_texts is a
        plain list[str] kept around for the map-reduce summarizer/translator,
        which need every chunk rather than a retrieval subset.
    """
    embeddings = _load_embeddings()
    docs = chunk_text_for_rag(text)

    if not docs:
        return None, []

    text_hash = hashlib.md5(text.encode("utf-8")).hexdigest()[:12]
    collection_name = f"legalease_{text_hash}"

    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=collection_name,
        collection_metadata={"hnsw:space": "cosine"},
    )

    chunk_texts = [d.page_content for d in docs]
    return vectorstore, chunk_texts


def get_retriever(vectorstore, k=5, use_mmr=True):
    """
    Build a LangChain retriever from the vector store.

    use_mmr=True fetches a larger candidate pool (fetch_k) and then re-ranks
    for diversity, so the top-k results cover different parts of the document
    instead of five near-identical chunks about the same clause.
    """
    if vectorstore is None:
        return None
    if use_mmr:
        return vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": k, "fetch_k": max(k * 4, 20), "lambda_mult": 0.5},
        )
    return vectorstore.as_retriever(search_kwargs={"k": k})


def retrieve_relevant_chunks(vectorstore, query, top_k=5, use_mmr=True):
    """
    Backwards-compatible helper: retrieve top-k chunks for a query and return
    them as a single joined string (used by summarizer/insights callers that
    don't need the raw Document objects).
    """
    retriever = get_retriever(vectorstore, k=top_k, use_mmr=use_mmr)
    if retriever is None:
        return ""
    docs = retriever.invoke(query)
    return "\n\n".join(d.page_content for d in docs)


def get_all_chunks(chunks):
    """Pass-through kept for the map-reduce summarizer/translator (unchanged)."""
    return chunks if chunks else []
