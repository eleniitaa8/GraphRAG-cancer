# src/demo_full.py
from __future__ import annotations

import argparse
import textwrap
import time
from typing import Any, Dict, Optional, Tuple

from .intent_classifier import classify_question_with_usage
from .query_types import QueryType, normalize_query_type
from .strategies.structural import answer_structural
from .strategies.local import answer_local
from .strategies.biomarker_rag import DEFAULT_EMBEDDINGS_PATH
from .rag_graph import run_graph_rag
from .strategies.exploratory import answer_exploratory
from .strategies.relational import run_relational_backend


def _shorten(text: Optional[str], max_len: int = 1200) -> str:
    if not text:
        return ""
    text = text.strip()
    if len(text) <= max_len:
        return text
    return text[: max_len - 3].rstrip() + "..."


def _print_header(title: str) -> None:
    bar = "=" * len(title)
    print(f"\n{title}\n{bar}")


def _decide_backend(question: str, intent: Dict[str, Any], relational_strategy: str) -> Tuple[QueryType, str]:
    qtype = normalize_query_type(intent["type"])
    q_lower = question.lower()

    if "knowledge graph" in q_lower and "related" in q_lower and qtype != QueryType.RELATIONAL:
        intent["original_type"] = intent["type"]
        intent["type"] = "RELATIONAL"
        qtype = QueryType.RELATIONAL

    backend = ""
    if qtype == QueryType.STRUCTURAL:
        backend = "STRUCTURAL"
    elif qtype == QueryType.LOCAL:
        backend = "LOCAL"
    elif qtype == QueryType.RELATIONAL:
        backend = "RELATIONAL"
    elif qtype == QueryType.EXPLORATORY:
        backend = "EXPLORATORY"
    else:
        backend = f"GRAPH_RAG_FALLBACK_{qtype.value}"

    return qtype, backend


def run_demo(question: str, *, expected_type: Optional[str], expected_backend: Optional[str], top_k: int, relational_strategy: str) -> None:
    overall_t0 = time.perf_counter()

    # Classification
    _print_header("1) Intent classification")
    t0 = time.perf_counter()
    intent, cls_usage = classify_question_with_usage(question)
    t_cls = time.perf_counter() - t0
    predicted_type = intent["type"]
    entities = intent.get("entities", {})
    notes = intent.get("notes")
    print(f"Question: {question}")
    print(f"Predicted type: {predicted_type} (expected={expected_type or 'n/a'})")
    print(f"Entities: {entities}")
    if notes:
        print(f"Notes: {notes}")
    if cls_usage:
        print(f"Classifier LLMUsage: {cls_usage}")
    print(f"Classification time: {t_cls:.3f}s")

    # Backend decision
    qtype, backend = _decide_backend(question, intent, relational_strategy)
    print(f"\nChosen backend: {backend} (expected={expected_backend or 'n/a'})")

    backend_usage = None
    backend_time = 0.0
    context_used = ""
    answer_text = ""

    # Route
    if backend == "STRUCTURAL":
        t0 = time.perf_counter()
        answer_text = answer_structural(intent)
        backend_time = time.perf_counter() - t0

    elif backend == "LOCAL":
        t0 = time.perf_counter()
        answer_text, backend_usage = answer_local(intent)
        backend_time = time.perf_counter() - t0

    elif backend == "GRAPH_RAG" or backend.startswith("GRAPH_RAG_FALLBACK"):
        t0 = time.perf_counter()
        answer_text, response, context_used, backend_usage = run_graph_rag(
            question=question,
            embeddings_path=DEFAULT_EMBEDDINGS_PATH,
            top_k=top_k,
        )
        backend_time = time.perf_counter() - t0

    elif backend == "RELATIONAL":
        t0 = time.perf_counter()
        answer_text, num_paths, backend_usage, context_used = run_relational_backend(
            intent,
            strategy=relational_strategy,
            include_context_block=False,
            return_context=True,
        )
        backend_time = time.perf_counter() - t0
        print(f"\nRelational paths found: {num_paths}")

    elif backend == "EXPLORATORY":
        t0 = time.perf_counter()
        answer_text, backend_usage, context_used = answer_exploratory(
            intent,
            return_context=True,
        )
        backend_time = time.perf_counter() - t0

    else:
        # Unknown/global fallback: use GraphRAG
        t0 = time.perf_counter()
        answer_text, response, context_used, backend_usage = run_graph_rag(
            question=question,
            embeddings_path=DEFAULT_EMBEDDINGS_PATH,
            top_k=top_k,
        )
        backend_time = time.perf_counter() - t0

    # Context preview
    if context_used:
        _print_header("2) Context sent to the LLM (truncated)")
        print(_shorten(context_used, max_len=2000))

    # Final answer
    _print_header("3) Final answer")
    print(answer_text.strip())

    # Metrics
    _print_header("4) Telemetry")
    print(f"Backend: {backend}")
    print(f"Total time: {time.perf_counter() - overall_t0:.3f}s")
    print(f" - Classification: {t_cls:.3f}s")
    print(f" - Backend:        {backend_time:.3f}s")
    print(f"Classifier usage: {cls_usage}")
    print(f"Backend usage:    {backend_usage}")
    if expected_type or expected_backend:
        print(f"Expected type/backend: {expected_type or '-'} / {expected_backend or '-'}")
        print(f"Predicted type/backend: {predicted_type} / {backend}")

    # Simple quality check (heuristic)
    qc_flags = []
    if "no clear focus" in answer_text.lower():
        qc_flags.append("Low: missing focus entity")
    if "no textual output" in answer_text.lower():
        qc_flags.append("Low: empty model output")
    if qc_flags:
        print(f"Quality flags: {', '.join(qc_flags)}")
    else:
        print("Quality flags: none detected (heuristic)")


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Step-by-step demo of the GraphRAG Cancer pipeline.")
    parser.add_argument("--question", required=True, help="User question to run through the pipeline.")
    parser.add_argument("--expected-type", default=None, help="Optional expected query type for comparison.")
    parser.add_argument("--expected-backend", default=None, help="Optional expected backend for comparison.")
    parser.add_argument("--top-k", type=int, default=4, help="Top-k docs/biomarkers for RAG backends.")
    parser.add_argument("--relational-strategy", default="shortest_path", choices=["shortest_path", "k_hop_paths", "neighborhood"])
    args = parser.parse_args()

    run_demo(
        question=args.question,
        expected_type=args.expected_type,
        expected_backend=args.expected_backend,
        top_k=args.top_k,
        relational_strategy=args.relational_strategy,
    )


if __name__ == "__main__":
    _cli()
