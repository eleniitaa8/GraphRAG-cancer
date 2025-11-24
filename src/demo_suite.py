# src/demo_suite.py
from __future__ import annotations

import argparse
from typing import List, Tuple

from .demo_full import run_demo


DEFAULT_CASES: List[Tuple[str, str, str]] = [
    (
        "List variants of EGFR.",
        "STRUCTURAL",
        "STRUCTURAL",
    ),
    (
        "Summarize targeted therapies for BRAF V600E in melanoma.",
        "LOCAL",
        "GRAPH_RAG",
    ),
    (
        "What evidence links EGFR L858R to tyrosine kinase inhibitors in NSCLC?",
        "RELATIONAL",
        "RELATIONAL",
    ),
    (
        "Explore biomarkers, genes and drugs related to BRAF-mutant melanoma.",
        "EXPLORATORY",
        "EXPLORATORY",
    ),
    (
        "Compare targeted therapies for EGFR-mutant NSCLC vs BRAF-mutant melanoma.",
        "GLOBAL",
        "GRAPH_RAG_FALLBACK_GLOBAL",
    ),
    (
        "Explain the basic rules of chess.",
        "UNKNOWN",
        "GRAPH_RAG_FALLBACK_UNKNOWN",
    ),
]


def run_suite(relational_strategy: str, top_k: int) -> None:
    for idx, (q, exp_type, exp_backend) in enumerate(DEFAULT_CASES, start=1):
        print("\n" + "#" * 80)
        print(f"# Demo case {idx}: {q}")
        print("#" * 80)
        run_demo(
            question=q,
            expected_type=exp_type,
            expected_backend=exp_backend,
            top_k=top_k,
            relational_strategy=relational_strategy,
        )


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Run a suite of demo_full scenarios across all backends."
    )
    parser.add_argument(
        "--relational-strategy",
        default="shortest_path",
        choices=["shortest_path", "k_hop_paths", "neighborhood"],
        help="Strategy for relational cases.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Top-k docs/biomarkers for RAG backends.",
    )
    args = parser.parse_args()
    run_suite(
        relational_strategy=args.relational_strategy,
        top_k=args.top_k,
    )


if __name__ == "__main__":
    _cli()
