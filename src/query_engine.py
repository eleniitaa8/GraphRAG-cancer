# src/query_engine.py
from __future__ import annotations

import argparse
import os
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, List, Tuple, Union

from .intent_classifier import classify_question_with_usage
from .llm_metrics import LLMUsage
from .query_types import QueryIntent, QueryType, normalize_query_type
from .strategies.structural import answer_structural
from .strategies.biomarker_rag import answer_biomarker_rag
from .strategies.exploratory import answer_exploratory
from .strategies.relational import run_relational_backend
from .strategies.local import answer_local

# Relational backend configuration
RELATIONAL_STRATEGY = os.getenv("RELATIONAL_STRATEGY", "shortest_path")
RELATIONAL_MAX_HOPS = int(os.getenv("RELATIONAL_MAX_HOPS", "4"))
RELATIONAL_MAX_PATHS = int(os.getenv("RELATIONAL_MAX_PATHS", "20"))


LOG_PATH = Path("logs/query_runs.jsonl")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _append_log(record: Dict[str, Any]) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _combine_llm_usage(usages: List[Optional[LLMUsage]]) -> Optional[Dict[str, Any]]:
    """
    Aggregate a list of LLMUsage objects into a single summary.

    - Sums tokens where they are known.
    - Sums calls.
    - Sums costs ONLY if all contributing usages have known cost.
      If any segment has calls>0 and unknown cost, the total cost is set to None.
    """
    any_usage = False
    prompt_sum = 0
    output_sum = 0
    total_sum = 0
    calls_sum = 0

    cost_usd_sum = 0.0
    cost_eur_sum = 0.0
    any_cost_known = False
    any_cost_unknown_segment = False

    for u in usages:
        if u is None:
            continue

        any_usage = True
        calls_sum += u.calls

        if u.prompt_tokens is not None:
            prompt_sum += u.prompt_tokens
        if u.output_tokens is not None:
            output_sum += u.output_tokens
        if u.total_tokens is not None:
            total_sum += u.total_tokens

        if u.calls > 0:
            if u.cost_usd is None and u.cost_eur is None:
                any_cost_unknown_segment = True
            else:
                any_cost_known = True
                if u.cost_usd is not None:
                    cost_usd_sum += u.cost_usd
                if u.cost_eur is not None:
                    cost_eur_sum += u.cost_eur

    if not any_usage:
        return None

    if total_sum == 0 and (prompt_sum or output_sum):
        total_sum = prompt_sum + output_sum

    # Si hay algún segmento con coste desconocido, el total se considera desconocido.
    if any_cost_unknown_segment:
        cost_usd_total = None
        cost_eur_total = None
    else:
        cost_usd_total = round(cost_usd_sum, 6) if any_cost_known and cost_usd_sum != 0.0 else None
        cost_eur_total = round(cost_eur_sum, 6) if any_cost_known and cost_eur_sum != 0.0 else None

    result: Dict[str, Any] = {
        "prompt_tokens": prompt_sum or None,
        "output_tokens": output_sum or None,
        "total_tokens": total_sum or None,
        "calls": calls_sum or None,
        "cost_usd": cost_usd_total,
        "cost_eur": cost_eur_total,
    }
    return result


def answer_question(
    question: str,
    top_k: int = 4,
    show_plan: bool = False,
    return_metadata: bool = False,
    relational_strategy: Optional[str] = None,
) -> Union[str, Tuple[str, Dict[str, Any]]]:
    """
    Main orchestrator entrypoint.

    - Classifies the question (+ records classifier LLM metrics).
    - Routes to structural or GraphRAG backend.
    - Logs timings and LLM usage to logs/query_runs.jsonl.

    If return_metadata=True, returns (answer, log_record_dict).
    Otherwise returns just the answer string.
    """
    overall_t0 = time.perf_counter()
    started_at = _utc_now_iso()

    # ---- Classification phase ----
    t_class_start = time.perf_counter()
    intent, classifier_usage = classify_question_with_usage(question)
    t_class_end = time.perf_counter()
    classification_seconds = t_class_end - t_class_start

    intent.setdefault("raw_question", question)

    query_type = normalize_query_type(intent["type"])
    effective_relational_strategy = relational_strategy or RELATIONAL_STRATEGY
    backend = ""
    backend_usage: Optional[LLMUsage] = None

    # ---- Simple rule-based override for knowledge-graph relational queries ----
    q_lower = question.lower()
    if "knowledge graph" in q_lower and "related" in q_lower:
        if query_type != QueryType.RELATIONAL:
            # Keep a trace of the original classification
            intent["original_type"] = intent["type"]
            intent["type"] = "RELATIONAL"
            query_type = QueryType.RELATIONAL

    # ---- Backend phase ----
    t_backend_start = time.perf_counter()

    if query_type == QueryType.STRUCTURAL:
        backend = "STRUCTURAL"
        t0_backend = time.time()
        answer = answer_structural(intent)
        backend_seconds = time.time() - t0_backend
        backend_usage = None

    elif query_type == QueryType.LOCAL:
        backend = "LOCAL"
        t0_backend = time.time()
        answer, backend_usage = answer_local(
            intent,
            top_k=top_k,
        )
        backend_seconds = time.time() - t0_backend

    elif query_type == QueryType.RELATIONAL:
        # Primary: path-based relational backend
        backend = "RELATIONAL"
        t0_backend = time.time()
        relational_text, num_paths, backend_usage, _ctx = run_relational_backend(
            intent,
            strategy=effective_relational_strategy,
            max_hops=RELATIONAL_MAX_HOPS,
            max_paths=RELATIONAL_MAX_PATHS,
        )
        backend_seconds = time.time() - t0_backend

        if num_paths == 0:
            # Fallback to GraphRAG when no explicit graph paths found
            backend = "RELATIONAL_FALLBACK_GRAPH_RAG"
            t0_backend = time.time()
            fallback_answer, backend_usage = answer_biomarker_rag(question, top_k)
            backend_seconds = time.time() - t0_backend
            answer = (
                "[Routing note] The relational graph backend did not find explicit "
                f"paths within {RELATIONAL_MAX_HOPS} hops. Falling back to a GraphRAG "
                "answer for this question.\n\n"
                + fallback_answer
            )
        else:
            answer = relational_text

    elif query_type == QueryType.EXPLORATORY:
        backend = "EXPLORATORY"
        t0_backend = time.time()
        answer, backend_usage, _ctx = answer_exploratory(intent)
        backend_seconds = time.time() - t0_backend

    else:
        # GLOBAL or UNKNOWN fallback
        backend = f"GRAPH_RAG_FALLBACK_{query_type.value}"
        t0_backend = time.time()
        fallback_answer, backend_usage = answer_biomarker_rag(question, top_k)
        backend_seconds = time.time() - t0_backend
        answer = (
            f"[Routing note] Query type {query_type.value} does not have a dedicated "
            "backend yet. Falling back to GraphRAG.\n\n"
            + fallback_answer
        )

    t_backend_end = time.perf_counter()
    backend_seconds = t_backend_end - t_backend_start

    finished_at = _utc_now_iso()
    duration_seconds = time.perf_counter() - overall_t0

    llm_total = _combine_llm_usage([classifier_usage, backend_usage])

    log_record: Dict[str, Any] = {
        "question": question,
        "intent": intent,
        "query_type": query_type.value,
        "backend": backend,
        "top_k": top_k,
        "started_at": started_at,
        "finished_at": finished_at,
        "duration_seconds": duration_seconds,
        "timings": {
            "classification_seconds": classification_seconds,
            "backend_seconds": backend_seconds,
        },
        "llm_usage": {
            "classifier": classifier_usage.to_dict(),
            "backend": backend_usage.to_dict() if backend_usage else None,
            "total": llm_total,
        },
    }

    _append_log(log_record)

    if show_plan:
        print("====== QUERY PLAN ======")
        print("Query type:", query_type.value)
        print("Backend:   ", backend)
        print("Entities:  ", json.dumps(intent.get("entities", {}), indent=2))
        print()

    if return_metadata:
        return answer, log_record

    return answer


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="End-to-end query engine: intent classification + routing + answer."
    )
    parser.add_argument(
        "--question",
        required=True,
        help="User question in free text",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Top-k documents/biomarkers for RAG backends.",
    )
    parser.add_argument(
        "--show-plan",
        action="store_true",
        help="Print routing plan (intent, backend) before the answer.",
    )
    parser.add_argument(
        "--return-metadata",
        action="store_true",
        help="Return metadata (log record) in addition to the answer.",
    )
    parser.add_argument(
        "--relational-strategy",
        choices=["shortest_path", "k_hop_paths", "neighborhood"],
        default=None,
        help="Path search strategy for RELATIONAL queries (default: shortest_path or RELATIONAL_STRATEGY env var).",
    )

    args = parser.parse_args()

    rel_strategy = args.relational_strategy

    result = answer_question(
        args.question,
        top_k=args.top_k,
        show_plan=args.show_plan,
        return_metadata=args.return_metadata,
        relational_strategy=rel_strategy,
    )

    if args.return_metadata:
        answer, metadata = result  # type: ignore[misc]
        print("====== ANSWER ======")
        print(answer)
        print()
        print("====== METADATA ======")
        print(json.dumps(metadata, indent=2, ensure_ascii=False))
    else:
        print("====== ANSWER ======")
        print(result)


if __name__ == "__main__":
    _cli()
