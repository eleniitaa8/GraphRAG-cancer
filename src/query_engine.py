# src/query_engine.py
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from typing import Optional

from .intent_classifier import classify_question
from .query_types import QueryIntent, QueryType, normalize_query_type
from .strategies.structural import answer_structural
from .strategies.biomarker_rag import answer_biomarker_rag

LOG_PATH = "logs/query_runs.jsonl"


def _ensure_log_dir() -> None:
    directory = os.path.dirname(LOG_PATH)
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)


def _log_run(record: dict) -> None:
    """
    Append a single JSONL record to logs/query_runs.jsonl.
    Best-effort: failures should not crash the main flow.
    """
    _ensure_log_dir()
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def answer_question(
    question: str,
    top_k: int = 4,
    show_plan: bool = False,
    embeddings_path: Optional[str] = None,
) -> str:
    """
    High-level entry point:
      - classify the question
      - route to the appropriate backend
      - log telemetry
      - return the answer as a string
    """
    start_monotonic = time.monotonic()
    started_at = datetime.utcnow().isoformat() + "Z"

    # 1) classification
    intent: QueryIntent = classify_question(question)
    qtype_enum: QueryType = normalize_query_type(intent.get("type"))
    qtype_str = qtype_enum.value

    # 2) routing
    backend = "GRAPH_RAG_FALLBACK"
    answer: str

    if qtype_enum == QueryType.STRUCTURAL:
        backend = "STRUCTURAL"
        answer = answer_structural(intent)
    elif qtype_enum in (QueryType.LOCAL, QueryType.RELATIONAL):
        backend = "GRAPH_RAG"
        answer = answer_biomarker_rag(question, top_k=top_k, embeddings_path=embeddings_path)
    else:
        backend = f"GRAPH_RAG_FALLBACK_{qtype_str}"
        routing_note = (
            f"[Routing note] Query type {qtype_str} is not yet handled explicitly. "
            "Falling back to biomarker GraphRAG.\n\n"
        )
        answer = routing_note + answer_biomarker_rag(
            question, top_k=top_k, embeddings_path=embeddings_path
        )

    finished_at = datetime.utcnow().isoformat() + "Z"
    duration = time.monotonic() - start_monotonic

    # 3) telemetry
    record = {
        "question": question,
        "intent": intent,
        "query_type": qtype_str,
        "backend": backend,
        "top_k": top_k,
        "started_at": started_at,
        "finished_at": finished_at,
        "duration_seconds": duration,
    }
    try:
        _log_run(record)
    except Exception:
        # We don't want logging issues to crash answering
        pass

    # 4) optionally show the "plan"
    if show_plan:
        plan_lines = [
            "====== QUERY PLAN ======",
            f"Query type: {qtype_str}",
            f"Backend:    {backend}",
            "Entities:   "
            + json.dumps(intent.get("entities", {}), ensure_ascii=False, indent=2),
        ]
        plan_text = "\n".join(plan_lines)
        return f"{plan_text}\n\n====== ANSWER ======\n{answer}"

    return answer


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="GraphRAG Cancer – query engine with intent classification and routing."
    )
    parser.add_argument(
        "--question",
        "-q",
        required=True,
        help="User question to answer.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Top-k documents to retrieve in the GraphRAG backend (default: 4).",
    )
    parser.add_argument(
        "--embeddings",
        type=str,
        default=None,
        help="Path to biomarker embeddings JSONL (defaults to internal strategy default).",
    )
    parser.add_argument(
        "--show-plan",
        action="store_true",
        help="If set, print the classification + routing plan before the answer.",
    )

    args = parser.parse_args()

    answer = answer_question(
        question=args.question,
        top_k=args.top_k,
        show_plan=bool(args.show_plan),
        embeddings_path=args.embeddings,
    )
    print(answer)


if __name__ == "__main__":
    _cli()
