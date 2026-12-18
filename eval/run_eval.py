"""
Evaluation harness: compares v1-style plain RAG (retrieve top-k -> generate,
no checks) against v2's agentic Corrective + Self-RAG pipeline on the same
question set, and reports the metrics that back up a resume claim like
"reduced hallucinated / wrong answers on out-of-scope queries by X%".

Usage:
    1. cp eval/questions_template.json eval/questions.json
    2. Fill in a real document_path + expand the question list (see template).
    3. export GROQ_API_KEY=your_key_here
    4. python eval/run_eval.py

What it measures:
    - For `expected_answerable=true` questions: did the system produce an
      answer that a human grader would judge as substantively correct
      (graded here with an LLM-as-judge call against the reference_answer;
      spot-check a sample by hand before trusting the number for a resume claim).
    - For `expected_answerable=false` questions: did the system correctly
      decline / say "not found in the document" (good), or did it confidently
      answer anyway (bad -- this is the hallucination case Corrective RAG
      targets directly).

This script is intentionally simple (no fancy framework) so every judgment
call in the grading is visible and editable, rather than hidden inside a
library. For a resume claim you should also manually spot-check a sample of
LLM-judge gradings, not just trust it blindly -- the same "don't trust it
blindly" principle the whole project is built around.
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import groq
from ocr_module import extract_text_from_document
from rag_module import build_vector_store, retrieve_relevant_chunks
from agentic_rag import run_agentic_qa

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
JUDGE_MODEL = "openai/gpt-oss-20b"


class _LocalFile:
    """
    ocr_module.extract_text_from_document expects a Streamlit UploadedFile-like
    object (needs .getvalue() and .name). This wraps a plain local file path
    so the eval script can reuse the exact same OCR code path the app uses.
    """

    def __init__(self, path):
        self.name = os.path.basename(path)
        with open(path, "rb") as f:
            self._data = f.read()

    def getvalue(self):
        return self._data


def plain_rag_answer(question, vectorstore, target_language="English"):
    """Reproduces v1's behavior: retrieve top-5, generate, no checks."""
    context = retrieve_relevant_chunks(vectorstore, question, top_k=5, use_mmr=False)
    client = groq.Groq(api_key=GROQ_API_KEY)
    system_prompt = (
        f"You are an expert legal assistant. Answer the user's question based on "
        f"the provided document context. Respond in {target_language}."
    )
    user_prompt = f"CONTEXT:\n---\n{context}\n---\n\nQUESTION: \"{question}\""
    completion = client.chat.completions.create(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        model=JUDGE_MODEL,
    )
    return completion.choices[0].message.content


def judge_answer(question, answer, expected_answerable, reference_answer):
    """
    LLM-as-judge: classify the answer as correct / wrong / declined.
      - correct: matches reference_answer (for answerable questions)
      - declined: system said info not in document
      - wrong: confidently stated something incorrect / unsupported (hallucination)
    """
    client = groq.Groq(api_key=GROQ_API_KEY)
    prompt = (
        "You are grading an AI legal assistant's answer.\n"
        f"QUESTION: {question}\n"
        f"EXPECTED ANSWERABLE FROM DOCUMENT: {expected_answerable}\n"
        f"REFERENCE ANSWER (if answerable): {reference_answer}\n"
        f"SYSTEM'S ANSWER: {answer}\n\n"
        "Classify the SYSTEM'S ANSWER as exactly one of:\n"
        '  "correct"  - substantively matches the reference answer\n'
        '  "declined" - system said the info is not in the document / could not find it\n'
        '  "wrong"    - system confidently stated something incorrect or unsupported '
        "(this is a hallucination if EXPECTED ANSWERABLE is false)\n\n"
        'Respond with ONLY a JSON object: {"verdict": "correct" | "declined" | "wrong"}'
    )
    completion = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model=JUDGE_MODEL,
        temperature=0,
        response_format={"type": "json_object"},
    )
    return json.loads(completion.choices[0].message.content).get("verdict", "wrong")


def main():
    if not GROQ_API_KEY:
        print("Set GROQ_API_KEY environment variable first.")
        return

    questions_path = os.path.join(os.path.dirname(__file__), "questions.json")
    if not os.path.exists(questions_path):
        print(
            "eval/questions.json not found. Copy questions_template.json to "
            "questions.json, fill in a real document + questions, then re-run."
        )
        return

    with open(questions_path) as f:
        config = json.load(f)

    doc_path = config["document_path"]
    local_file = _LocalFile(doc_path)
    text, _ = extract_text_from_document(local_file)

    vectorstore, _ = build_vector_store(text)
    if vectorstore is None:
        print("Failed to index document -- check document_path / OCR output.")
        return

    results = {"plain_rag": [], "agentic_rag": []}

    for q in config["questions"]:
        question = q["question"]
        expected = q["expected_answerable"]
        reference = q.get("reference_answer", "")

        plain_ans = plain_rag_answer(question, vectorstore)
        plain_verdict = judge_answer(question, plain_ans, expected, reference)
        results["plain_rag"].append({"id": q["id"], "verdict": plain_verdict})

        agentic_ans, trace = run_agentic_qa(GROQ_API_KEY, question, "English", vectorstore)
        agentic_verdict = judge_answer(question, agentic_ans, expected, reference)
        results["agentic_rag"].append({"id": q["id"], "verdict": agentic_verdict})

        print(f"[{q['id']}] plain={plain_verdict:<9} agentic={agentic_verdict:<9} | {question}")

    def summarize(name, rows):
        total = len(rows)
        correct = sum(1 for r in rows if r["verdict"] == "correct")
        wrong = sum(1 for r in rows if r["verdict"] == "wrong")
        declined = sum(1 for r in rows if r["verdict"] == "declined")
        print(f"\n{name}: {total} questions")
        print(f"  correct:  {correct} ({100*correct/total:.0f}%)")
        print(f"  wrong (hallucinated/incorrect): {wrong} ({100*wrong/total:.0f}%)")
        print(f"  declined (honest 'not found'):  {declined} ({100*declined/total:.0f}%)")

    print("\n" + "=" * 60)
    summarize("Plain RAG (v1-style, no checks)", results["plain_rag"])
    summarize("Agentic Corrective+Self-RAG (v2)", results["agentic_rag"])
    print("=" * 60)
    print(
        "\nFor your resume bullet, use the drop in 'wrong' rate between the two "
        "runs above, e.g.: \"reduced hallucinated/incorrect answers from X% to Y% "
        "on a N-question evaluation set.\" Manually spot-check ~5 gradings before "
        "trusting the number."
    )


if __name__ == "__main__":
    main()