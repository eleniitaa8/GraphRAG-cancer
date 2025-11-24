# src/strategy_cli.py
from __future__ import annotations

import argparse
from typing import Dict, List, Tuple

from .query_types import QueryIntent
from .strategies.structural import answer_structural
from .strategies.biomarker_rag import answer_biomarker_rag
from .strategies.exploratory import answer_exploratory
from .strategies.relational import run_relational_backend


def _build_intent(
    query_type: str,
    question: str,
    entities: Dict[str, List[str]],
) -> QueryIntent:
    """
    Lightweight helper to assemble a QueryIntent without calling the classifier.
    """
    return {
        "type": query_type,
        "entities": entities,
        "raw_question": question,
    }


def _parse_entities(args: argparse.Namespace) -> Dict[str, List[str]]:
    """
    Collect entities from CLI flags. Empty lists are omitted.
    """
    ent: Dict[str, List[str]] = {}
    if args.gene:
        ent["gene"] = args.gene
    if args.biomarker:
        ent["biomarker"] = args.biomarker
    if args.drug:
        ent["drug"] = args.drug
    if args.cancer_type:
        ent["cancer_type"] = args.cancer_type
    return ent


def _cmd_structural(args: argparse.Namespace) -> None:
    intent = _build_intent("STRUCTURAL", args.question, _parse_entities(args))
    answer = answer_structural(intent)
    print(answer)


def _cmd_graph_rag(args: argparse.Namespace) -> None:
    answer, usage = answer_biomarker_rag(
        question=args.question,
        top_k=args.top_k,
        embeddings_path=args.embeddings,
        model=args.model,
        temperature=args.temperature,
        max_output_tokens=args.max_output_tokens,
        embedding_model=args.embedding_model,
    )
    print(answer)
    if usage:
        print("\n--- LLM usage ---")
        print(usage)


def _cmd_exploratory(args: argparse.Namespace) -> None:
    intent = _build_intent("EXPLORATORY", args.question, _parse_entities(args))
    answer, usage, _ctx = answer_exploratory(
        intent,
        max_hops=args.max_hops,
        model=args.model,
        temperature=args.temperature,
        max_output_tokens=args.max_output_tokens,
    )
    print(answer)
    if usage:
        print("\n--- LLM usage ---")
        print(usage)


def _cmd_relational(args: argparse.Namespace) -> None:
    intent = _build_intent("RELATIONAL", args.question, _parse_entities(args))
    answer, num_paths, usage = run_relational_backend(
        intent,
        strategy=args.strategy,
        max_hops=args.max_hops,
        max_paths=args.max_paths,
    )
    print(answer)
    print(f"\n--- Telemetry ---\npaths_found={num_paths}")
    if usage:
        print(usage)


def _add_entity_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--gene", action="append", help="Gene symbol (repeatable)")
    parser.add_argument("--biomarker", action="append", help="Biomarker/variant name (repeatable)")
    parser.add_argument("--drug", action="append", help="Drug/regimen (repeatable)")
    parser.add_argument("--cancer-type", action="append", dest="cancer_type", help="Cancer type (repeatable)")


def _make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Direct strategy runners (bypass intent classifier).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # STRUCTURAL
    p_struct = sub.add_parser("structural", help="Run the STRUCTURAL backend directly.")
    p_struct.add_argument("--question", required=True)
    _add_entity_flags(p_struct)
    p_struct.set_defaults(func=_cmd_structural)

    # GRAPH_RAG
    p_gr = sub.add_parser("graph_rag", help="Run the GraphRAG (biomarker) backend directly.")
    p_gr.add_argument("--question", required=True)
    p_gr.add_argument("--top-k", type=int, default=4)
    p_gr.add_argument("--embeddings", default=None, help="Path to embeddings JSONL.")
    p_gr.add_argument("--model", default=None, help="LLM model override.")
    p_gr.add_argument("--temperature", type=float, default=None)
    p_gr.add_argument("--max-output-tokens", type=int, default=None)
    p_gr.add_argument("--embedding-model", default=None)
    p_gr.set_defaults(func=_cmd_graph_rag)

    # EXPLORATORY
    p_exp = sub.add_parser("exploratory", help="Run the EXPLORATORY backend directly.")
    p_exp.add_argument("--question", required=True)
    p_exp.add_argument("--max-hops", type=int, default=4)
    p_exp.add_argument("--model", default=None)
    p_exp.add_argument("--temperature", type=float, default=None)
    p_exp.add_argument("--max-output-tokens", type=int, default=None)
    _add_entity_flags(p_exp)
    p_exp.set_defaults(func=_cmd_exploratory)

    # RELATIONAL
    p_rel = sub.add_parser("relational", help="Run the RELATIONAL backend directly.")
    p_rel.add_argument("--question", required=True)
    p_rel.add_argument("--strategy", choices=["shortest_path", "k_hop_paths", "neighborhood"], default="shortest_path")
    p_rel.add_argument("--max-hops", type=int, default=4)
    p_rel.add_argument("--max-paths", type=int, default=20)
    _add_entity_flags(p_rel)
    p_rel.set_defaults(func=_cmd_relational)

    return parser


def main() -> None:
    parser = _make_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
