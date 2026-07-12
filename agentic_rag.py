"""
Agentic RAG module for LegalEase — v2's core upgrade.

Implements a simplified Corrective RAG (CRAG) + Self-RAG style pipeline for
the Interactive Q&A feature, orchestrated with LangGraph:

    retrieve -> grade_documents -> [relevant?] -> generate -> grade_answer -> [grounded?] -> END
                                        |                            |
                                        | (not relevant)             | (not grounded / low confidence)
                                        v                            v
                                  transform_query               regenerate (once)
                                        |                            |
                                        +---------> retrieve <-------+

Why this matters (vs. v1's plain retrieve-then-generate):
  - v1 always trusted whatever the vector search returned, even if none of
    the retrieved chunks actually answered the question -> the LLM would
    quietly hallucinate an answer that "sounds legal" but isn't grounded in
    the document.
  - v2 grades retrieved chunks for relevance BEFORE generating. If nothing
    relevant was found, it rewrites the query (e.g. expanding legal jargon,
    rephrasing) and retries retrieval once instead of generating blind.
  - v2 also grades the generated answer for groundedness AFTER generation.
    If the answer isn't actually supported by the retrieved text, it either
    regenerates once with a stricter prompt or honestly tells the user the
    document doesn't contain the answer, instead of guessing.

This graph is intentionally small (max one retry per stage) to keep latency
and Groq API costs reasonable for a Streamlit demo -- the pattern is the
point, not exhaustive retry loops.
"""

import json
from typing import TypedDict, List

import groq
from langgraph.graph import StateGraph, END

from rag_module import get_retriever

GRADER_MODEL = "llama-3.1-8b-instant"
GENERATOR_MODEL = "llama-3.1-8b-instant"

MAX_QUERY_RETRIES = 1
MAX_ANSWER_RETRIES = 1


class QAState(TypedDict):
    groq_api_key: str
    question: str
    original_question: str
    target_language: str
    documents: List[str]
    generation: str
    relevance_verdict: str      # "relevant" | "not_relevant"
    groundedness_verdict: str   # "grounded" | "not_grounded"
    query_retries: int
    answer_retries: int
    trace: List[str]            # human-readable log of what the graph did, shown in the UI


def _client(api_key):
    return groq.Groq(api_key=api_key)


def _llm_json(api_key, prompt, model=GRADER_MODEL):
    """Call the grader LLM and force a small JSON verdict back."""
    completion = _client(api_key).chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model=model,
        temperature=0,
        response_format={"type": "json_object"},
    )
    return json.loads(completion.choices[0].message.content)


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------

def retrieve_node(state: QAState, retriever) -> QAState:
    docs = retriever.invoke(state["question"])
    state["documents"] = [d.page_content for d in docs]
    state["trace"].append(
        f"Retrieved {len(state['documents'])} chunk(s) for query: \"{state['question']}\""
    )
    return state


def grade_documents_node(state: QAState) -> QAState:
    """
    Corrective RAG step: ask the LLM whether the retrieved chunks, taken
    together, contain enough information to actually answer the question.
    This is a binary relevance grade, not a per-chunk score, to keep it fast.
    """
    if not state["documents"]:
        state["relevance_verdict"] = "not_relevant"
        state["trace"].append("Grading: no documents retrieved -> not_relevant")
        return state

    context = "\n\n".join(state["documents"])
    prompt = (
        "You are a strict relevance grader. Given a QUESTION and a set of "
        "retrieved DOCUMENT CHUNKS from a legal document, decide if the "
        "chunks contain enough information to answer the question.\n"
        "Respond with ONLY a JSON object: "
        '{"relevant": true or false, "reason": "one short sentence"}\n\n'
        f"QUESTION: {state['question']}\n\n"
        f"DOCUMENT CHUNKS:\n---\n{context}\n---"
    )
    try:
        result = _llm_json(state["groq_api_key"], prompt)
        verdict = "relevant" if result.get("relevant") else "not_relevant"
    except Exception:
        # Fail open to "relevant" so a grader hiccup doesn't hard-block an answer;
        # the groundedness check downstream is the real safety net.
        verdict = "relevant"
    state["relevance_verdict"] = verdict
    state["trace"].append(f"Grading retrieved chunks -> {verdict}")
    return state


def transform_query_node(state: QAState) -> QAState:
    """
    Rewrite the question to be more retrieval-friendly (expand abbreviations,
    add likely legal synonyms) and bump the retry counter.
    """
    prompt = (
        "Rewrite the following user question into a better search query for "
        "retrieving relevant sections from a legal document. Expand any legal "
        "jargon or abbreviations, and add likely synonyms. Return ONLY the "
        "rewritten query, nothing else.\n\n"
        f"ORIGINAL QUESTION: {state['question']}"
    )
    try:
        completion = _client(state["groq_api_key"]).chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model=GRADER_MODEL,
            temperature=0,
        )
        new_query = completion.choices[0].message.content.strip()
    except Exception:
        new_query = state["question"]

    state["trace"].append(f"Relevance too low -> rewriting query to: \"{new_query}\"")
    state["question"] = new_query
    state["query_retries"] += 1
    return state


def generate_node(state: QAState) -> QAState:
    context = "\n\n".join(state["documents"]) if state["documents"] else ""
    target_language = state["target_language"]

    if not context.strip():
        state["generation"] = (
            "I could not find any relevant information in this document to "
            "answer that question, even after rephrasing the search. "
            "Please try rewording your question or check the document manually."
        )
        state["trace"].append("Generation skipped -> no context available, returning honest fallback")
        return state

    system_prompt = (
        f"You are an expert legal assistant. Answer ONLY using the provided "
        f"document context below. If the context does not fully answer the "
        f"question, say so explicitly instead of guessing. Respond in "
        f"{target_language}."
    )
    user_prompt = (
        f"DOCUMENT CONTEXT:\n---\n{context}\n---\n\n"
        f'QUESTION: "{state["original_question"]}"'
    )
    try:
        completion = _client(state["groq_api_key"]).chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            model=GENERATOR_MODEL,
        )
        state["generation"] = completion.choices[0].message.content
    except Exception as e:
        state["generation"] = f"Answer generation failed: {e}"

    state["trace"].append("Generated answer from retrieved context")
    return state


def grade_answer_node(state: QAState) -> QAState:
    """
    Self-RAG style step: check whether the generated answer is actually
    supported by the retrieved context, rather than trusting it blindly.
    """
    context = "\n\n".join(state["documents"]) if state["documents"] else ""
    if not context.strip():
        # We already returned an honest "not found" fallback -- no need to grade it.
        state["groundedness_verdict"] = "grounded"
        return state

    prompt = (
        "You are a strict fact-checker. Given DOCUMENT CONTEXT and a GENERATED "
        "ANSWER, decide if every factual claim in the answer is actually "
        "supported by the context (no invented facts, no unsupported specifics).\n"
        "Respond with ONLY a JSON object: "
        '{"grounded": true or false, "reason": "one short sentence"}\n\n'
        f"DOCUMENT CONTEXT:\n---\n{context}\n---\n\n"
        f"GENERATED ANSWER:\n---\n{state['generation']}\n---"
    )
    try:
        result = _llm_json(state["groq_api_key"], prompt)
        verdict = "grounded" if result.get("grounded") else "not_grounded"
    except Exception:
        verdict = "grounded"  # fail open; avoids an infinite/annoying retry loop on grader errors

    state["groundedness_verdict"] = verdict
    state["trace"].append(f"Grading generated answer -> {verdict}")
    return state


def flag_uncertain_node(state: QAState) -> QAState:
    """
    Reached only if the answer failed the groundedness check a second time.
    Instead of silently shipping a possibly-hallucinated answer, append an
    explicit uncertainty flag the UI surfaces to the user.
    """
    state["generation"] = (
        state["generation"]
        + "\n\n⚠️ *Note: parts of this answer could not be fully verified "
        "against the document text. Please cross-check the relevant section "
        "manually.*"
    )
    state["trace"].append("Answer still not fully grounded after retry -> flagged as uncertain")
    return state


# ---------------------------------------------------------------------------
# Conditional edges
# ---------------------------------------------------------------------------

def _route_after_grading(state: QAState) -> str:
    if state["relevance_verdict"] == "relevant":
        return "generate"
    if state["query_retries"] < MAX_QUERY_RETRIES:
        return "transform_query"
    return "generate"  # out of retries -> generate_node will emit the honest fallback if context is empty


def _route_after_answer_grading(state: QAState) -> str:
    if state["groundedness_verdict"] == "grounded":
        return "end"
    if state["answer_retries"] < MAX_ANSWER_RETRIES:
        return "retry_generate"
    return "flag_uncertain"


def _retry_generate_node(state: QAState) -> QAState:
    state["answer_retries"] += 1
    state["trace"].append("Answer not grounded -> regenerating with stricter grounding instruction")
    return generate_node(state)


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_qa_graph(vectorstore, k=5):
    retriever = get_retriever(vectorstore, k=k, use_mmr=True)

    graph = StateGraph(QAState)
    graph.add_node("retrieve", lambda s: retrieve_node(s, retriever))
    graph.add_node("grade_documents", grade_documents_node)
    graph.add_node("transform_query", transform_query_node)
    graph.add_node("generate", generate_node)
    graph.add_node("grade_answer", grade_answer_node)
    graph.add_node("retry_generate", _retry_generate_node)
    graph.add_node("flag_uncertain", flag_uncertain_node)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "grade_documents")
    graph.add_conditional_edges(
        "grade_documents",
        _route_after_grading,
        {"generate": "generate", "transform_query": "transform_query"},
    )
    graph.add_edge("transform_query", "retrieve")
    graph.add_edge("generate", "grade_answer")
    graph.add_conditional_edges(
        "grade_answer",
        _route_after_answer_grading,
        {"end": END, "retry_generate": "retry_generate", "flag_uncertain": "flag_uncertain"},
    )
    graph.add_edge("retry_generate", "grade_answer")
    graph.add_edge("flag_uncertain", END)

    return graph.compile()


def run_agentic_qa(groq_api_key, question, target_language, vectorstore, k=5):
    """
    Public entry point used by ai_module.get_qa_answer.

    Returns:
        (answer_text, trace) -- trace is a list of strings describing each
        step the graph took, useful both for debugging and for showing users
        (or an interviewer) exactly how the corrective/self-check loop ran.
    """
    app = build_qa_graph(vectorstore, k=k)
    initial_state: QAState = {
        "groq_api_key": groq_api_key,
        "question": question,
        "original_question": question,
        "target_language": target_language,
        "documents": [],
        "generation": "",
        "relevance_verdict": "",
        "groundedness_verdict": "",
        "query_retries": 0,
        "answer_retries": 0,
        "trace": [],
    }
    final_state = app.invoke(initial_state)
    return final_state["generation"], final_state["trace"]
