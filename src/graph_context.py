# src/graph_context.py
from __future__ import annotations

from typing import List, Dict, Any, Optional
import argparse
import json

from .db import get_driver


# --------- Serialization helpers --------- #

def _serialize_biomarker(node) -> Dict[str, Any]:
    if node is None:
        return {}
    props = dict(node)
    return {
        "name": props.get("name"),
        "biomarker_type": props.get("biomarker_type"),
        "source": props.get("source"),
    }


def _serialize_gene(node) -> Optional[Dict[str, Any]]:
    if node is None:
        return None
    props = dict(node)
    return {
        "symbol": props.get("symbol"),
        "name": props.get("name") or props.get("full_name"),
        "source": props.get("source"),
    }


def _serialize_variant(node) -> Optional[Dict[str, Any]]:
    if node is None:
        return None
    props = dict(node)
    return {
        "name": props.get("name"),
        "hgvs": props.get("hgvs"),
        "source": props.get("source"),
    }


def _serialize_cancer_type(node) -> Optional[Dict[str, Any]]:
    if node is None:
        return None
    props = dict(node)
    return {
        "name": props.get("name"),
        "display_name": props.get("display_name") or props.get("displayName"),
        "doid": props.get("disease_doid") or props.get("doid"),
        "source": props.get("source"),
    }


def _serialize_drug(node) -> Optional[Dict[str, Any]]:
    if node is None:
        return None
    props = dict(node)
    return {
        "name": props.get("name"),
        "ncit_id": props.get("ncit_id"),
        "source": props.get("source"),
    }


def _serialize_source(node) -> Optional[Dict[str, Any]]:
    if node is None:
        return None
    props = dict(node)
    return {
        "source_id": props.get("source_id"),
        "source_type": props.get("source_type"),
        "title": props.get("title"),
        "citation_id": props.get("citation_id"),
        "asco_abstract_id": props.get("asco_abstract_id"),
        "pmc_id": props.get("pmc_id"),
    }


def _serialize_evidence(e_node, source_nodes: List[Any]) -> Optional[Dict[str, Any]]:
    if e_node is None:
        return None
    e = dict(e_node)
    sources = [
        s for s in (_serialize_source(s) for s in (source_nodes or []))
        if s is not None
    ]
    return {
        "evidence_id": e.get("evidence_id") or e.get("id"),
        "name": e.get("name"),
        "statement": e.get("statement") or e.get("description"),
        "description": e.get("description"),
        "evidence_type": e.get("evidence_type"),
        "evidence_level": e.get("evidence_level"),
        "evidence_rating": e.get("evidence_rating"),
        "evidence_direction": e.get("evidence_direction"),
        "significance": e.get("significance"),
        "status": e.get("status"),
        "sources": sources,
    }


# --------- Core TX function --------- #

def _build_graph_context_for_biomarker_tx(
    tx, biomarker_name: str
) -> Optional[Dict[str, Any]]:
    """
    Low-level function executed inside a Neo4j read transaction.
    Returns a JSON-like dict for a single biomarker, or None if not found.
    """

    # 1) Biomarker + variants + genes + cancers + drugs
    query_basic = """
    MATCH (b:Biomarker {name: $biomarker_name})
    OPTIONAL MATCH (b)-[:HAS_VARIANT]->(v:Variant)
    OPTIONAL MATCH (v)-[:IN_GENE]->(g:Gene)
    OPTIONAL MATCH (b)-[:ASSOCIATED_WITH_CANCER]->(c:CancerType)
    OPTIONAL MATCH (b)<-[:ABOUT_BIOMARKER]-(e:EvidenceItem)-[:INVOLVES_DRUG]->(d:Drug)
    RETURN b,
           collect(DISTINCT v) AS variants,
           collect(DISTINCT g) AS genes,
           collect(DISTINCT c) AS cancer_types,
           collect(DISTINCT d) AS drugs
    """

    record = tx.run(query_basic, biomarker_name=biomarker_name).single()

    if record is None:
        # Biomarker not found in the graph
        return None

    b_node = record["b"]
    variant_nodes = record["variants"] or []
    gene_nodes = record["genes"] or []
    cancer_nodes = record["cancer_types"] or []
    drug_nodes = record["drugs"] or []

    biomarker = _serialize_biomarker(b_node)
    variants = [
        v for v in (_serialize_variant(v) for v in variant_nodes) if v is not None
    ]
    genes = [
        g for g in (_serialize_gene(g) for g in gene_nodes) if g is not None
    ]
    cancer_types = [
        c for c in (_serialize_cancer_type(c) for c in cancer_nodes) if c is not None
    ]
    drugs = [
        d for d in (_serialize_drug(d) for d in drug_nodes) if d is not None
    ]

    # 2) Evidence items + their sources
    query_evidence = """
    MATCH (b:Biomarker {name: $biomarker_name})<-[:ABOUT_BIOMARKER]-(e:EvidenceItem)
    OPTIONAL MATCH (e)-[:HAS_SOURCE]->(s:Source)
    RETURN e,
           collect(DISTINCT s) AS sources
    """

    evidence_rows = list(tx.run(query_evidence, biomarker_name=biomarker_name))
    evidence_items: List[Dict[str, Any]] = []

    for row in evidence_rows:
        e_node = row["e"]
        source_nodes = row["sources"] or []
        e_serialized = _serialize_evidence(e_node, source_nodes)
        if e_serialized is not None:
            evidence_items.append(e_serialized)

    context: Dict[str, Any] = {
        "biomarker": biomarker.get("name") or biomarker_name,
        "biomarker_type": biomarker.get("biomarker_type"),
        "source": biomarker.get("source"),
        "variants": variants,
        "genes": genes,
        "cancer_types": cancer_types,
        "drugs": drugs,
        "evidence_items": evidence_items,
    }

    return context


# --------- Public API (structured) --------- #

def build_graph_context_for_biomarker(
    biomarker_name: str,
) -> Optional[Dict[str, Any]]:
    """
    High-level helper: opens a driver + session and returns the graph context
    for a single biomarker (or None if not found).
    """
    with get_driver() as driver:
        with driver.session() as session:
            return session.execute_read(
                _build_graph_context_for_biomarker_tx, biomarker_name
            )


def build_graph_context_for_biomarkers(
    biomarker_names: List[str],
) -> List[Dict[str, Any]]:
    """
    Convenience helper for multiple biomarkers. Skips those not found.
    """
    biomarker_names = [name for name in biomarker_names if name]
    if not biomarker_names:
        return []

    with get_driver() as driver:
        with driver.session() as session:
            results: List[Dict[str, Any]] = []
            for name in biomarker_names:
                ctx = session.execute_read(
                    _build_graph_context_for_biomarker_tx, name
                )
                if ctx is not None:
                    results.append(ctx)
            return results


# --------- Formatting to text (for RAG prompts) --------- #

def _shorten(text: Optional[str], max_len: int = 280) -> str:
    if not text:
        return ""
    text = text.strip()
    if len(text) <= max_len:
        return text
    return text[: max_len - 3].rstrip() + "..."


def format_graph_context(graph_context: List[Dict[str, Any]]) -> str:
    """
    Turn a list of biomarker graph contexts into a readable multi-section text
    block that we can inject into a RAG prompt.
    """
    lines: List[str] = []
    lines.append("GRAPH CONTEXT")
    lines.append("============")
    lines.append("")

    for ctx in graph_context:
        biomarker = ctx.get("biomarker") or "Unknown biomarker"
        btype = ctx.get("biomarker_type") or "unknown_type"

        lines.append(f"Biomarker: {biomarker}  (type: {btype})")

        # Genes
        genes = ctx.get("genes") or []
        if genes:
            lines.append("  Genes:")
            for g in genes:
                symbol = g.get("symbol") or "?"
                name = g.get("name") or ""
                lines.append(f"    - {symbol} {f'({name})' if name else ''}")
        else:
            lines.append("  Genes: (none linked in graph)")

        # Cancer types
        cancers = ctx.get("cancer_types") or []
        if cancers:
            lines.append("  Cancer types:")
            for c in cancers:
                cname = c.get("name") or "Unknown cancer"
                doid = c.get("doid")
                if doid:
                    lines.append(f"    - {cname} [DOID:{doid}]")
                else:
                    lines.append(f"    - {cname}")
        else:
            lines.append("  Cancer types: (none linked in graph)")

        # Drugs
        drugs = ctx.get("drugs") or []
        if drugs:
            lines.append("  Drugs / therapies:")
            for d in drugs:
                dname = d.get("name") or "Unknown drug"
                ncit = d.get("ncit_id")
                if ncit:
                    lines.append(f"    - {dname} [NCIT:{ncit}]")
                else:
                    lines.append(f"    - {dname}")
        else:
            lines.append("  Drugs / therapies: (none linked in graph)")

        # Evidence
        evidence_items = ctx.get("evidence_items") or []
        if evidence_items:
            lines.append("  Evidence items:")
            for e in evidence_items:
                eid = e.get("evidence_id") or "?"
                etype = e.get("evidence_type") or "UNKNOWN_TYPE"
                level = e.get("evidence_level") or "?"
                direction = e.get("evidence_direction") or "?"
                significance = e.get("significance") or "?"
                statement = _shorten(e.get("statement") or e.get("description"))

                lines.append(
                    f"    - Evidence {eid}: type={etype}, level={level}, "
                    f"direction={direction}, significance={significance}"
                )
                if statement:
                    lines.append(f"      Statement: {statement}")

                sources = e.get("sources") or []
                if sources:
                    lines.append("      Sources:")
                    for s in sources:
                        stype = s.get("source_type") or "UNKNOWN_SOURCE_TYPE"
                        cit = s.get("citation_id") or s.get("asco_abstract_id") or s.get("pmc_id") or "no-id"
                        title = _shorten(s.get("title"), max_len=160)
                        lines.append(f"        - {stype} {cit}: {title}")
                else:
                    lines.append("      Sources: (no linked publications in graph)")
        else:
            lines.append("  Evidence items: (none found in graph)")

        lines.append("")  # Blank line between biomarkers

    return "\n".join(lines)


# --------- Simple CLI for debugging --------- #

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect graph context for one or more biomarkers."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--biomarker",
        type=str,
        help='Single biomarker name, e.g. "EGFR L858R".',
    )
    group.add_argument(
        "--biomarkers",
        type=str,
        help='Comma-separated biomarker names, e.g. "EGFR L858R,BRAF V600E".',
    )
    parser.add_argument(
        "--as-text",
        action="store_true",
        help="Print formatted text context instead of raw JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    if args.biomarker:
        ctx = build_graph_context_for_biomarker(args.biomarker)
        if args.as_text:
            text = format_graph_context([ctx] if ctx else [])
            print(text)
        else:
            print(json.dumps(ctx, indent=2, ensure_ascii=False))
    else:
        names = [s.strip() for s in args.biomarkers.split(",") if s.strip()]
        ctxs = build_graph_context_for_biomarkers(names)
        if args.as_text:
            text = format_graph_context(ctxs)
            print(text)
        else:
            print(json.dumps(ctxs, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
