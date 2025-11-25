# src/strategies/exploratory.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from ..db import get_driver
from ..query_types import QueryIntent
from ..rag import generate_answer_with_usage
from ..llm_metrics import LLMUsage
from ..context_builder import (
    build_exploratory_context_from_neighborhood,
    format_hybrid_context_for_exploratory,
)

import os

DEFAULT_MAX_HOPS = 4

@dataclass
class FocusSpec:
    """
    Represents the chosen focus entity for exploratory graph search.
    """
    label: str           # e.g. "Biomarker", "Gene", "CancerType", "Drug"
    match_property: str  # e.g. "name" or "symbol"
    value: str           # value to match in the graph (e.g. "EGFR", "EGFR exon 19 deletions")
    source: str          # which entity slot it came from in QueryIntent: "biomarker", "gene", etc.


# Priority order: biomarker > gene > cancer_type > drug
ENTITY_PRIORITY = [
    ("biomarker", "Biomarker", "name"),
    ("gene", "Gene", "symbol"),
    ("cancer_type", "CancerType", "name"),
    ("drug", "Drug", "name"),
]


def _infer_entities_from_question_with_graph(
    session,
    question: str,
    limit_per_kind: int = 5,
) -> Dict[str, List[str]]:
    """
    Fallback: if the classifier returned no entities, scan the raw question
    against node names/symbols to recover likely entities for exploratory focus.
    """
    q = (question or "").strip()
    if not q:
        return {}

    inferred: Dict[str, List[str]] = {}
    kind_label_pairs = [
        ("biomarker", "Biomarker"),
        ("gene", "Gene"),
        ("variant", "Variant"),
        ("cancer_type", "CancerType"),
        ("drug", "Drug"),
    ]

    for kind, label in kind_label_pairs:
        cypher = f"""
        MATCH (n:{label})
        WHERE (
          (n.name   IS NOT NULL AND toLower($q) CONTAINS toLower(n.name)) OR
          (n.symbol IS NOT NULL AND toLower($q) CONTAINS toLower(n.symbol))
        )
        RETURN DISTINCT coalesce(n.symbol, n.name) AS name
        LIMIT $limit
        """
        rows = session.run(cypher, q=q, limit=limit_per_kind).data()
        names = [
            (r.get("name") or "").strip()
            for r in rows
            if isinstance(r.get("name"), str) and (r.get("name") or "").strip()
        ]
        if names:
            inferred[kind] = names

    return inferred


def _resolve_focus_node(
    session,
    label: str,
    prop: str,
    raw_value: str,
) -> Any | None:
    """
    Try to resolve a (label, prop, raw_value) triple to an actual Neo4j node.

    Strategy:
      1) Exact match on property.
      2) Case-insensitive equality.
      3) Fuzzy match using CONTAINS in either direction, preferring shorter names.
    """
    value = (raw_value or "").strip()
    if not value:
        return None

    # 1) Exact match
    query_exact = f"""
    MATCH (n:{label} {{{prop}: $value}})
    RETURN n
    LIMIT 1
    """
    rec = session.run(query_exact, value=value).single()
    if rec:
        return rec["n"]

    # 2) Case-insensitive equality
    query_ieq = f"""
    MATCH (n:{label})
    WHERE toLower(n.{prop}) = toLower($value)
    RETURN n
    LIMIT 1
    """
    rec = session.run(query_ieq, value=value).single()
    if rec:
        return rec["n"]

    # 3) Fuzzy "contains" in either direction
    query_fuzzy = f"""
    MATCH (n:{label})
    WHERE toLower(n.{prop}) CONTAINS toLower($value)
       OR toLower($value) CONTAINS toLower(n.{prop})
    RETURN n
    ORDER BY size(n.{prop}) ASC  // prefer more specific / shorter names
    LIMIT 1
    """
    rec = session.run(query_fuzzy, value=value).single()
    if rec:
        return rec["n"]

    return None


def choose_focus_entity(intent: QueryIntent) -> FocusSpec | None:
    """
    Decide which entity to treat as the exploration focus, and ensure
    it actually exists in the graph.

    Priority:
      1) biomarker
      2) gene
      3) cancer_type
      4) drug

    For each candidate string, we:
      - Try to resolve it to a real node (exact, case-insensitive, fuzzy).
      - If successful, we return a FocusSpec with the canonical property value.
      - If no biomarker matches (e.g. "BRAF-mutant"), we fall back to gene, etc.
    """
    entities = intent.get("entities") or {}

    driver = get_driver()
    with driver.session() as session:
        # If no entities detected, try to infer directly from the raw question
        if not any(v for v in entities.values()):
            inferred = _infer_entities_from_question_with_graph(
                session,
                intent.get("raw_question") or "",
            )
            if inferred:
                entities = inferred

        for key, label, prop in ENTITY_PRIORITY:
            values: list[str] = entities.get(key) or []
            for raw_value in values:
                node = _resolve_focus_node(session, label, prop, raw_value)
                if node is None:
                    continue

                props = dict(node)
                canonical_value = props.get(prop) or raw_value

                return FocusSpec(
                    label=label,
                    match_property=prop,
                    value=canonical_value,
                    source=f"intent:{key}",
                )

    # No suitable focus node found for any entity type
    return None


def _node_to_entry(node: Any) -> Dict[str, Any]:
    """
    Convert a Neo4j Node into a simple dict with useful fields for display.
    We avoid assuming too many schema details; instead we try common property names.
    """
    if node is None:
        return {}

    props = dict(node)
    labels = list(getattr(node, "labels", []))

    # Name heuristics
    name = (
        props.get("name")
        or props.get("symbol")
        or props.get("title")
        or props.get("display_name")
        or props.get("label")
        # For EvidenceItem, 'statement' is often the most informative text
        or props.get("statement")
        or "<unnamed>"
    )

    # ID heuristics: prefer evidence_id for EvidenceItem, citation/source IDs for Source
    id_: Any = None
    if "EvidenceItem" in labels and "evidence_id" in props:
        id_ = props["evidence_id"]
    elif "Source" in labels:
        id_ = (
            props.get("source_id")
            or props.get("citation_id")
            or props.get("pmid")
            or props.get("id")
        )
    else:
        id_ = (
            props.get("source_id")
            or props.get("citation_id")
            or props.get("civic_id")
            or props.get("pmid")
            or props.get("id")
        )

    # Summary / description heuristics
    summary = (
        props.get("statement")        # EvidenceItem main text
        or props.get("summary")
        or props.get("description")
        or props.get("evidence_statement")
        or props.get("title")
    )

    entry: Dict[str, Any] = {
        "name": name,
        "id": id_,
        "labels": labels,
        "props": props,
    }

    if summary:
        entry["summary"] = summary

    return entry


def build_exploratory_neighborhood(
    focus: FocusSpec,
    max_hops: int = DEFAULT_MAX_HOPS,
) -> Dict[str, Any]:
    """
    Explore a 1–max_hops neighborhood around the focus entity in the Neo4j graph.

    Returns a dict with:
      - "focus": dict describing the focus node (or a warning if not found)
      - "genes", "variants", "biomarkers", "cancer_types", "drugs",
        "evidence_items", "sources": lists of node entries.
    """
    driver = get_driver()

    max_hops_int = int(max_hops)

    query = f"""
    MATCH (n:{focus.label} {{{focus.match_property}: $value}})
    OPTIONAL MATCH (n)-[*1..{max_hops_int}]-(m)
    WHERE m <> n
    RETURN n AS focus, collect(DISTINCT m) AS neighbors
    """

    with driver.session() as session:
        record = session.run(query, value=focus.value).single()

    if record is None:
        # Focus node not found in the graph
        return {
            "focus": {
                "label": focus.label,
                "name": focus.value,
                "id": None,
                "props": {},
                "warning": f"No {focus.label} node found with {focus.match_property}='{focus.value}'.",
            },
            "genes": [],
            "variants": [],
            "biomarkers": [],
            "cancer_types": [],
            "drugs": [],
            "evidence_items": [],
            "sources": [],
        }

    focus_node = record["focus"]
    neighbors = record["neighbors"] or []

    focus_entry = _node_to_entry(focus_node)
    focus_entry["label"] = focus.label

    neighborhood: Dict[str, Any] = {
        "focus": focus_entry,
        "genes": [],
        "variants": [],
        "biomarkers": [],
        "cancer_types": [],
        "drugs": [],
        "evidence_items": [],
        "sources": [],
    }

    for node in neighbors:
        entry = _node_to_entry(node)
        labels = entry.get("labels") or []

        if "Gene" in labels:
            neighborhood["genes"].append(entry)
        elif "Variant" in labels:
            neighborhood["variants"].append(entry)
        elif "Biomarker" in labels:
            neighborhood["biomarkers"].append(entry)
        elif "CancerType" in labels:
            neighborhood["cancer_types"].append(entry)
        elif "Drug" in labels:
            neighborhood["drugs"].append(entry)
        elif "EvidenceItem" in labels:
            neighborhood["evidence_items"].append(entry)
        elif "Source" in labels:
            neighborhood["sources"].append(entry)

    return neighborhood


def _format_simple_list(title: str, entries: List[Dict[str, Any]]) -> List[str]:
    """
    Format a simple bullet list section. Returns a list of lines (without trailing newline).
    """
    if not entries:
        return []

    lines: List[str] = []
    lines.append("")
    lines.append(title)
    lines.append("-" * len(title))

    for e in entries:
        name = e.get("name") or "<unnamed>"
        id_ = e.get("id")
        if id_:
            lines.append(f"- {name} (ID: {id_})")
        else:
            lines.append(f"- {name}")

    return lines


def _format_evidence_section(
    evidence_items: List[Dict[str, Any]],
    max_examples: int = 3,
) -> List[str]:
    """
    Format a section summarizing evidence items: total count + a few examples.
    For EvidenceItem nodes we try to show the statement and key metadata.
    """
    if not evidence_items:
        return []

    lines: List[str] = []
    title = "Evidence items"
    lines.append("")
    lines.append(title)
    lines.append("-" * len(title))

    total = len(evidence_items)
    lines.append(f"- Total evidence items in neighborhood: {total}")

    examples = evidence_items[:max_examples]
    if examples:
        lines.append("")
        lines.append(f"Example evidence ({min(max_examples, total)}):")
        for e in examples:
            eid = e.get("id")
            props = e.get("props", {}) or {}

            statement = e.get("summary") or props.get("statement") or "<no summary>"
            evidence_type = props.get("evidence_type")
            direction = props.get("evidence_direction")
            level = props.get("evidence_level")
            significance = props.get("significance")

            # Build a little metadata suffix like "(type=PREDICTIVE, direction=SUPPORTS, level=A, significance=SENSITIVITYRESPONSE)"
            meta_parts: List[str] = []
            if evidence_type:
                meta_parts.append(f"type={evidence_type}")
            if direction:
                meta_parts.append(f"direction={direction}")
            if level:
                meta_parts.append(f"level={level}")
            if significance:
                meta_parts.append(f"significance={significance}")

            if meta_parts:
                statement = f"{statement} ({', '.join(meta_parts)})"

            if eid:
                lines.append(f"- [{eid}] {statement}")
            else:
                lines.append(f"- {statement}")

    return lines


def build_exploratory_context_text(
    neighborhood: Dict[str, Any],
    original_question: Optional[str] = None,
) -> str:
    """
    Build a multi-section text representation of the exploratory neighborhood.
    This is what we'll feed to the LLM as "graph context".
    """
    focus_entry = neighborhood.get("focus") or {}
    focus_label = focus_entry.get("label", "<unknown>")
    focus_name = focus_entry.get("name", "<unknown>")
    focus_id = focus_entry.get("id")
    warning = focus_entry.get("warning")

    lines: List[str] = []

    if original_question:
        lines.append("User question:")
        lines.append(original_question)
        lines.append("")
        lines.append("=" * 40)
        lines.append("")

    lines.append("Graph neighborhood context")
    lines.append("=========================")
    lines.append("")
    lines.append("Focus entity")
    lines.append("------------")

    header = f"{focus_label}: {focus_name}"
    if focus_id:
        header += f" (ID: {focus_id})"
    lines.append(header)

    if warning:
        lines.append("")
        lines.append(warning)
        return "\n".join(lines)

    # Add simple sections for each neighbor category
    lines.extend(_format_simple_list("Related genes", neighborhood.get("genes", [])))
    lines.extend(_format_simple_list("Related variants", neighborhood.get("variants", [])))
    lines.extend(_format_simple_list("Related biomarkers", neighborhood.get("biomarkers", [])))
    lines.extend(_format_simple_list("Related cancer types", neighborhood.get("cancer_types", [])))
    lines.extend(_format_simple_list("Related drugs", neighborhood.get("drugs", [])))
    lines.extend(_format_evidence_section(neighborhood.get("evidence_items", [])))
    lines.extend(_format_simple_list("Sources", neighborhood.get("sources", [])))

    has_neighbors = any(
        neighborhood.get(key)
        for key in ["genes", "variants", "biomarkers", "cancer_types", "drugs", "evidence_items", "sources"]
    )
    if not has_neighbors:
        lines.append("")
        lines.append(
            "No additional neighbors (genes, variants, biomarkers, cancer types, drugs, evidence, sources) "
            "were found within the given hop radius of the focus entity in the current graph."
        )

    return "\n".join(lines)


def _get_exploratory_model_config(
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_output_tokens: Optional[int] = None,
) -> Tuple[str, float, int]:
    """
    Determine which Gemini model + parameters to use for exploratory answers.
    Reuses GRAPH_RAG_* env vars by default.
    """
    # Fall back to the same model config used for GraphRAG
    model_name = model or os.getenv("GRAPH_RAG_MODEL", "gemini-2.5-flash")

    if temperature is None:
        try:
            temperature = float(os.getenv("GRAPH_RAG_TEMPERATURE", "0.0"))
        except ValueError:
            temperature = 0.0

    if max_output_tokens is None:
        try:
            max_output_tokens = int(os.getenv("GRAPH_RAG_MAX_OUTPUT_TOKENS", "4096"))
        except ValueError:
            max_output_tokens = 4096

    return model_name, float(temperature), int(max_output_tokens)


def answer_exploratory(
    intent: QueryIntent,
    *,
    max_hops: int = DEFAULT_MAX_HOPS,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_output_tokens: Optional[int] = None,
    return_context: bool = False,
) -> Tuple[str, Optional[LLMUsage], Optional[str]]:
    """
    Uses Neo4j to explore a neighborhood around the focus entity and returns
    an LLM-generated answer, along with LLMUsage metadata.

    Pipeline:
      1. Choose focus entity from QueryIntent.
      2. Explore 1..max_hops hops around the focus in the graph.
      3. Build a hybrid context (focus card + neighborhood summary) via ContextBuilder.
         - If ContextBuilder fails (e.g. entity docs missing), fall back to the
           legacy text formatter.
      4. Call the RAG LLM wrapper with (question, context_block).
    """
    focus = choose_focus_entity(intent)
    if focus is None:
        return (
            "I couldn't identify a clear focus entity (biomarker, gene, cancer type, or drug) "
            "from your question to run an exploratory graph search.",
            None,
            None,
        )

    question = intent.get("raw_question") or "No raw_question provided in QueryIntent."
    neighborhood = build_exploratory_neighborhood(focus, max_hops=max_hops)

    # Build context via ContextBuilder; fall back to legacy formatter on error.
    try:
        hybrid_context, ctx_debug = build_exploratory_context_from_neighborhood(
            question=question,
            focus_entry=neighborhood.get("focus") or {},
            neighborhood=neighborhood,
            entity_index=None,  # let ContextBuilder lazily load the default index
        )
        context_block = format_hybrid_context_for_exploratory(hybrid_context)
    except Exception:
        # Robust fallback: if entity index or ContextBuilder misbehaves,
        # keep the old graph-only neighborhood context.
        context_block = build_exploratory_context_text(
            neighborhood,
            original_question=question,
        )

    model_name, model_temp, model_max_tokens = _get_exploratory_model_config(
        model=model,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
    )

    answer_text, response, usage = generate_answer_with_usage(
        question=question,
        context_block=context_block,
        model_name=model_name,
        temperature=model_temp,
        max_output_tokens=model_max_tokens,
    )

    if usage is None and response is not None:
        usage = None

    return answer_text, usage, context_block if return_context else None


if __name__ == "__main__":
    # Simple debug entry point:
    demo_intent: QueryIntent = {
        "type": "EXPLORATORY",
        "entities": {
            "biomarker": [],
            "gene": ["BRAF"],
            "drug": [],
            "cancer_type": [],
        },
        "raw_question": "Explore biomarkers, genes and drugs related to BRAF-mutant melanoma.",
    }

    demo_max_hops = DEFAULT_MAX_HOPS

    # 1) Build and show the graph neighborhood context via the new HybridContext flow
    focus = choose_focus_entity(demo_intent)
    if focus is None:
        print("Could not determine a focus entity from the demo intent.")
    else:
        neighborhood = build_exploratory_neighborhood(focus, max_hops=demo_max_hops)

        try:
            hybrid_context, _ = build_exploratory_context_from_neighborhood(
                question=demo_intent.get("raw_question") or "",
                focus_entry=neighborhood.get("focus") or {},
                neighborhood=neighborhood,
            )
            context_block = format_hybrid_context_for_exploratory(hybrid_context)
        except Exception:
            # Fallback to legacy formatter if something goes wrong
            context_block = build_exploratory_context_text(
                neighborhood,
                original_question=demo_intent.get("raw_question"),
            )

        print("===== GRAPH CONTEXT SENT TO LLM =====")
        print(context_block)
        print("===== END GRAPH CONTEXT =====\n")

        # 2) Call the exploratory backend (which will call the LLM with the same hop radius)
        answer, usage, _ctx = answer_exploratory(
            demo_intent,
            max_hops=demo_max_hops,
            return_context=True,
        )
        print("=== LLM exploratory answer ===")
        print(answer)
        if usage:
            print("\n--- LLM usage ---")
            print(usage)
