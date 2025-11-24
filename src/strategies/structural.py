# src/strategies/structural.py
from __future__ import annotations

import os
import re
from typing import Any, Dict, List

from dotenv import load_dotenv
from neo4j import GraphDatabase

from ..query_types import QueryIntent, QueryType

# Load environment variables so we get NEO4J_URI / USER / PASSWORD
load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USER")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")


def _run_query(cypher: str, parameters: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Tiny helper to run a Cypher query and return a list of dicts.

    We intentionally keep this local to the strategies module so we don't
    depend on any other internal helpers.
    """
    if not (NEO4J_URI and NEO4J_USER and NEO4J_PASSWORD):
        raise RuntimeError(
            "NEO4J_URI, NEO4J_USER or NEO4J_PASSWORD are not set. "
            "Check your .env or environment variables."
        )

    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    try:
        with driver.session() as session:
            result = session.run(cypher, **parameters)
            # Convert Neo4j records to plain dicts
            return [dict(record) for record in result]
    finally:
        driver.close()


def _infer_gene_from_question(question: str) -> List[str]:
    """
    Fallback: if the classifier didn't extract a gene, try to infer it from the question
    and validate against the graph.
    """
    if not question:
        return []

    # Simple token heuristic: uppercase alphanumerics length >=3
    tokens = re.findall(r"[A-Za-z0-9]+", question)
    candidates = [t for t in tokens if t.isupper() and len(t) >= 3]

    inferred: List[str] = []
    seen = set()
    for sym in candidates:
        if sym in seen:
            continue
        rows = _run_query(
            "MATCH (g:Gene) WHERE toLower(g.symbol)=toLower($sym) RETURN g.symbol AS sym LIMIT 1",
            {"sym": sym},
        )
        if rows:
            val = rows[0].get("sym") or sym
            inferred.append(val)
            seen.add(val)

    return inferred


def list_variants_for_gene(gene_symbol: str) -> List[Dict[str, Any]]:
    """
    Return variants associated with a given gene symbol.

    This uses the (v:Variant)-[:IN_GENE]->(g:Gene) pattern.
    """
    cypher = """
    MATCH (g:Gene {symbol: $gene_symbol})<-[:IN_GENE]-(v:Variant)
    RETURN DISTINCT
        coalesce(v.name, v.symbol, $gene_symbol + ' variant') AS name,
        properties(v) AS props
    ORDER BY name
    """
    return _run_query(cypher, {"gene_symbol": gene_symbol})


def list_drugs_for_gene(gene_symbol: str) -> List[Dict[str, Any]]:
    """
    Return drugs associated with variants of a given gene symbol.

    Pattern (one possible path given your schema):
      (g:Gene)<-[:IN_GENE]-(v:Variant)<-[:HAS_VARIANT]-(b:Biomarker)
      (b)<-[:ABOUT_BIOMARKER]-(e:EvidenceItem)-[:INVOLVES_DRUG]->(d:Drug)
    """
    cypher = """
    MATCH (g:Gene {symbol: $gene_symbol})<-[:IN_GENE]-(v:Variant)
    MATCH (b:Biomarker)-[:HAS_VARIANT]->(v)
    MATCH (e:EvidenceItem)-[:ABOUT_BIOMARKER]->(b)
    MATCH (e)-[:INVOLVES_DRUG]->(d:Drug)
    RETURN DISTINCT
        coalesce(d.name, d.symbol, 'Unknown drug') AS name,
        properties(d) AS props
    ORDER BY name
    """
    return _run_query(cypher, {"gene_symbol": gene_symbol})


def answer_structural(intent: QueryIntent) -> str:
    """
    Answer a STRUCTURAL question using Neo4j.

    For this sprint, we support:
      - "List variants of GENE"
      - "List drugs for GENE"

    We look at:
      - intent["type"] to ensure it's STRUCTURAL
      - intent["entities"]["gene"] for the gene symbol
      - intent["raw_question"] to detect whether it's asking for variants or drugs
    """
    # Safety check
    qtype = intent.get("type", "").upper()
    if qtype != QueryType.STRUCTURAL.value:
        return (
            f"answer_structural was called with intent.type={qtype!r}, "
            f"but it is designed for STRUCTURAL only."
        )

    entities = intent.get("entities") or {}
    genes = entities.get("gene") or []
    if not genes:
        genes = _infer_gene_from_question(intent.get("raw_question") or "")
    if not genes:
        return (
            "I recognized this as a structural question, but no gene entity was detected. "
            "Currently I only handle questions like 'List variants of EGFR' "
            "or 'List drugs for EGFR'."
        )

    # For now, we assume a single main gene
    gene_symbol = genes[0]

    question = (intent.get("raw_question") or "").lower()

    # Very simple routing based on keywords
    wants_variants = "variant" in question or "mutat" in question
    wants_drugs = "drug" in question or "therapy" in question or "tki" in question

    if wants_variants and not wants_drugs:
        rows = list_variants_for_gene(gene_symbol)
        if not rows:
            return f"No variants found for gene {gene_symbol} in the current graph."

        lines: List[str] = []
        lines.append(f"Structural answer: variants of {gene_symbol}")
        lines.append("")
        for row in rows:
            name = row.get("name") or "(unnamed variant)"
            lines.append(f"- {name}")
        return "\n".join(lines)

    if wants_drugs and not wants_variants:
        rows = list_drugs_for_gene(gene_symbol)
        if not rows:
            return f"No drugs associated with gene {gene_symbol} variants in the current graph."

        lines = []
        lines.append(
            f"Structural answer: drugs associated with {gene_symbol} variants in the graph"
        )
        lines.append("")
        for row in rows:
            name = row.get("name") or "(unnamed drug)"
            lines.append(f"- {name}")
        return "\n".join(lines)

    # If it's not clearly variants vs drugs, explain the current limitations
    return (
        "I classified this as a STRUCTURAL question, but I could not determine whether "
        "you wanted a list of variants or a list of drugs.\n\n"
        "For now, I only support:\n"
        "- 'List variants of GENE'\n"
        "- 'List drugs for GENE'"
    )
