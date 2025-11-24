# src/eval_bench.py
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import yaml  # Requires PyYAML: pip install pyyaml

from .query_engine import answer_question

EVAL_LOG_PATH = Path("logs/eval_results.jsonl")


def _run_single_query(
    item: Dict[str, Any],
    top_k: int,
    save_log: bool = True,
) -> Dict[str, Any]:
    """
    Run a single evaluation query through the full query_engine and
    collect routing + usage metrics.
    """
    qid = item.get("id")
    question = item["question"]
    expected_type = item.get("expected_type")
    expected_backend = item.get("expected_backend")

    t0 = time.perf_counter()
    answer, meta = answer_question(
        question,
        top_k=top_k,
        show_plan=False,
        return_metadata=True,
    )
    elapsed = time.perf_counter() - t0

    # meta is the same dict that we append to logs/query_runs.jsonl
    predicted_type = meta.get("query_type")
    backend = meta.get("backend")
    llm_usage = meta.get("llm_usage") or {}

    # Evaluate matches (if expected values provided)
    type_match = (
        expected_type is None or predicted_type == expected_type
    )
    backend_match = (
        expected_backend is None or backend == expected_backend
    )

    # LLM usage sanity: required for any backend that is not purely structural.
    # For exploratory, we allow no usage when the backend short-circuits due to missing focus.
    def _backend_requires_llm(name: str | None) -> bool:
        if not name:
            return False
        return "STRUCTURAL" not in name

    backend_usage = (llm_usage or {}).get("backend")
    usage_ok = True
    if _backend_requires_llm(backend):
        usage_ok = backend_usage is not None
        if not usage_ok:
            lower_answer = (answer or "").lower()
            if "couldn't identify a clear focus" in lower_answer or "could not identify a clear focus" in lower_answer:
                usage_ok = True

    result: Dict[str, Any] = {
        "id": qid,
        "question": question,
        "expected_type": expected_type,
        "predicted_type": predicted_type,
        "type_match": type_match,
        "expected_backend": expected_backend,
        "predicted_backend": backend,
        "backend_match": backend_match,
        "duration_seconds": elapsed,
        "llm_usage": llm_usage,
        "usage_ok": usage_ok,
        # Optionally include the answer for manual inspection
        "answer_preview": (answer or "")[:500],
    }

    if save_log:
        EVAL_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with EVAL_LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")

    return result


def run_benchmark(
    eval_file: str = "eval/queries.yaml",
    top_k: int = 4,
    save_log: bool = True,
) -> None:
    """
    Run the full evaluation benchmark and print a short summary.
    """
    path = Path(eval_file)
    if not path.exists():
        raise FileNotFoundError(f"Eval file not found: {eval_file}")

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or []

    if not isinstance(data, list):
        raise ValueError(f"Eval file {eval_file} must contain a list of queries.")

    results: List[Dict[str, Any]] = []

    print(f"Running evaluation on {len(data)} queries from {eval_file} ...\n")

    for item in data:
        res = _run_single_query(item, top_k=top_k, save_log=save_log)
        results.append(res)

        usage_note = "" if res.get("usage_ok") else " [usage missing]"
        print(
            f"- {res.get('id') or '(no id)'}:"
            f" type={res['predicted_type']} (exp={res.get('expected_type')})"
            f", backend={res['predicted_backend']} (exp={res.get('expected_backend')})"
            f", duration={res['duration_seconds']:.3f}s"
            f"{usage_note}"
        )

    # ---- Summary stats ----
    n = len(results)
    if n == 0:
        print("\nNo queries to evaluate.")
        return

    type_matches = sum(1 for r in results if r["type_match"])
    backend_matches = sum(1 for r in results if r["backend_match"])
    usage_checks = sum(
        1
        for r in results
        if ("STRUCTURAL" not in (r["predicted_backend"] or "")) and r.get("usage_ok")
    )
    llm_expected = sum(
        1 for r in results if "STRUCTURAL" not in (r["predicted_backend"] or "")
    )

    # Average cost & latency
    total_cost_usd = 0.0
    total_cost_known = 0
    total_duration = 0.0

    for r in results:
        total_duration += r["duration_seconds"]
        total_usage = (r["llm_usage"] or {}).get("total") or {}
        cost = total_usage.get("cost_usd")
        if isinstance(cost, (int, float)):
            total_cost_usd += float(cost)
            total_cost_known += 1

    avg_latency = total_duration / n
    avg_cost_usd = (
        total_cost_usd / total_cost_known if total_cost_known > 0 else None
    )

    print("\n====== EVAL SUMMARY ======")
    print(f"Queries evaluated: {n}")
    print(f"Type accuracy:     {type_matches}/{n} ({type_matches/n:.1%})")
    print(f"Backend accuracy:  {backend_matches}/{n} ({backend_matches/n:.1%})")
    if llm_expected > 0:
        print(f"LLM usage present: {usage_checks}/{llm_expected} ({usage_checks/llm_expected:.1%})")
    print(f"Avg latency/query: {avg_latency:.3f} s")

    if avg_cost_usd is not None:
        print(f"Avg cost/query:    ${avg_cost_usd:.6f} USD")
    else:
        print("Avg cost/query:    (unknown – some cost_usd fields were None)")

    print("\nDetailed per-query results saved to:", EVAL_LOG_PATH if save_log else "(not saved)")
    print("Raw query runs are still logged in logs/query_runs.jsonl by the query engine.")
    

def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Run a small evaluation benchmark over the query engine."
    )
    parser.add_argument(
        "--eval-file",
        type=str,
        default="eval/queries.yaml",
        help="YAML file with evaluation queries.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Top-k documents/biomarkers for RAG backends.",
    )
    parser.add_argument(
        "--no-log",
        action="store_true",
        help="Do not write per-query results to logs/eval_results.jsonl.",
    )

    args = parser.parse_args()
    run_benchmark(
        eval_file=args.eval_file,
        top_k=args.top_k,
        save_log=not args.no_log,
    )


if __name__ == "__main__":
    _cli()
