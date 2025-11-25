# src/documents.py
"""
Utilities to build RAG-ready 'documents' from the oncology Neo4j graph.

Originally this module focused on biomarker-centric documents.
Sprint 13 extends it to generic entity-level "cards" for the main labels.
"""

from typing import List, Dict, Any

from .queries import get_biomarker_summaries, get_sources_for_biomarker
from .db import get_driver


def _slugify(text: str) -> str:
    """Very simple slug for IDs."""
    return (
        text.lower()
        .replace(" ", "_")
        .replace("/", "_")
        .replace(",", "")
        .replace("(", "")
        .replace(")", "")
    )


def _dedup(values: List[Any]) -> List[Any]:
    """Return a list with duplicates removed, preserving order and skipping falsy values."""
    seen = set()
    out: List[Any] = []
    for v in values:
        if not v:
            continue
        if v in seen:
            continue
        seen.add(v)
        out.append(v)
    return out


def _make_entity_id(label: str, key: str) -> str:
    """
    Build a deterministic ID for an entity card.

    Examples:
        entity:gene:egfr
        entity:biomarker:egfr_l858r
    """
    return f"entity:{label.lower()}:{_slugify(key)}"


def _neighbor_entries(label: str, keys: List[str]) -> List[Dict[str, str]]:
    """
    Convert a list of neighbor keys into a list of {key, id} objects
    suitable for graph_neighbors.
    """
    return [
        {"key": key, "id": _make_entity_id(label, key)}
        for key in _dedup(keys)
        if key
    ]


# -----------------------------------------------------------------------------
# Existing biomarker-centric document builder (kept as-is for backward compat)
# -----------------------------------------------------------------------------


def make_biomarker_documents() -> List[Dict[str, Any]]:
    """
    Build one document per biomarker using `get_biomarker_summaries`.

    Each document has:
      - id: a stable string ID for the biomarker
      - text: a human-readable summary
      - metadata: structured fields for filtering
    """
    summaries = get_biomarker_summaries()
    docs: List[Dict[str, Any]] = []

    for s in summaries:
        biomarker = s["biomarker"]
        biomarker_type = s["biomarker_type"]
        cancer_types = s["cancer_types"] or []
        drugs = s["drugs"] or []
        evidence_statements = s["evidence_statements"] or []

        # Optional: fetch source/publication info for this biomarker
        source_info = get_sources_for_biomarker(biomarker)
        sources = []
        if source_info and source_info.get("sources"):
            sources = source_info["sources"]

        num_sources = len(sources)
        # Take up to 3 key sources by title (or source_id as fallback)
        top_sources = sources[:3]
        top_sources_titles = [
            (src.get("title") or src.get("source_id") or "(untitled source)")
            for src in top_sources
        ]
        top_sources_citations = [
            src.get("citation_id")
            for src in top_sources
            if src.get("citation_id")
        ]

        slug = _slugify(biomarker)
        doc_id = f"biomarker:{slug}"

        # Build a simple text block; this is what you would embed later.
        lines: List[str] = []
        lines.append(f"Biomarker: {biomarker}")
        if biomarker_type:
            lines.append(f"Type: {biomarker_type}")
        if cancer_types:
            lines.append("Associated cancer types: " + ", ".join(cancer_types))
        if drugs:
            lines.append("Related drugs: " + ", ".join(drugs))
        if evidence_statements:
            lines.append("Evidence statements:")
            for i, ev in enumerate(evidence_statements, start=1):
                lines.append(f"  ({i}) {ev}")

        if top_sources_titles:
            lines.append("Key sources (publications):")
            for title in top_sources_titles:
                lines.append(f"  - {title}")

        text = "\n".join(lines)

        metadata: Dict[str, Any] = {
            "entity": "biomarker",
            "biomarker": biomarker,
            "biomarker_type": biomarker_type,
            "cancer_types": cancer_types,
            "drugs": drugs,
            "num_evidence": len(evidence_statements),
            # New: basic source/publication info
            "num_sources": num_sources,
            "source_titles": top_sources_titles,
            "source_citation_ids": top_sources_citations,
            # Existing origin flag kept as-is
            "source": "neo4j-local",
        }

        docs.append(
            {
                "id": doc_id,
                "text": text,
                "metadata": metadata,
            }
        )

    return docs


# -----------------------------------------------------------------------------
# New: generic entity-level "card" documents
# -----------------------------------------------------------------------------


def _gene_entity_documents() -> List[Dict[str, Any]]:
    with get_driver() as driver:
        result = driver.execute_query(
            """
            MATCH (g:Gene)
            OPTIONAL MATCH (g)<-[:IN_GENE]-(v:Variant)
            OPTIONAL MATCH (v)<-[:HAS_VARIANT]-(b:Biomarker)
            OPTIONAL MATCH (b)-[:ASSOCIATED_WITH_CANCER]->(c:CancerType)
            OPTIONAL MATCH (b)<-[:ABOUT_BIOMARKER]-(e:EvidenceItem)
            OPTIONAL MATCH (e)-[:INVOLVES_DRUG]->(d:Drug)
            OPTIONAL MATCH (e)-[:HAS_SOURCE]->(s:Source)
            RETURN
              g.symbol AS symbol,
              g.name AS name,
              g.hgnc_id AS hgnc_id,
              collect(DISTINCT v.name) AS variants,
              collect(DISTINCT b.name) AS biomarkers,
              collect(DISTINCT c.short_name) AS cancer_types,
              collect(DISTINCT d.name) AS drugs,
              collect(DISTINCT e.evidence_id) AS evidence_ids,
              collect(DISTINCT s.citation_id) AS source_citations
            ORDER BY symbol
            """,
            database_="neo4j",
        )

    docs: List[Dict[str, Any]] = []
    for record in result.records:
        symbol = record["symbol"]
        if not symbol:
            continue

        key = symbol
        name = record["name"]
        hgnc_id = record["hgnc_id"]

        variants = record["variants"] or []
        biomarkers = record["biomarkers"] or []
        cancer_types = record["cancer_types"] or []
        drugs = record["drugs"] or []
        evidence_ids = record["evidence_ids"] or []
        source_citations = record["source_citations"] or []

        graph_properties = {
            "symbol": symbol,
            "name": name,
            "hgnc_id": hgnc_id,
        }

        graph_neighbors = {
            "variants": _neighbor_entries("Variant", variants),
            "biomarkers": _neighbor_entries("Biomarker", biomarkers),
            "cancer_types": _neighbor_entries("CancerType", cancer_types),
            "drugs": _neighbor_entries("Drug", drugs),
            "evidence_items": _neighbor_entries("EvidenceItem", evidence_ids),
            "sources": _neighbor_entries("Source", source_citations),
        }

        lines: List[str] = [f"Gene: {symbol}"]
        if name:
            lines.append(f"Name: {name}")
        if hgnc_id:
            lines.append(f"HGNC ID: {hgnc_id}")
        if variants:
            lines.append("Known variants: " + ", ".join(_dedup(variants)))
        if biomarkers:
            lines.append("Associated biomarkers: " + ", ".join(_dedup(biomarkers)))
        if cancer_types:
            lines.append("Associated cancer types: " + ", ".join(_dedup(cancer_types)))
        if drugs:
            lines.append("Drugs with evidence related to this gene: " + ", ".join(_dedup(drugs)))
        if evidence_ids:
            lines.append("Evidence items: " + ", ".join(_dedup(evidence_ids)))
        if source_citations:
            lines.append("Key sources (citations): " + ", ".join(_dedup(source_citations)))

        doc_id = _make_entity_id("Gene", key)
        docs.append(
            {
                "id": doc_id,
                "text": "\n".join(lines),
                "metadata": {
                    "entity_type": "Gene",
                    "entity_key": key,
                    "labels": ["Gene"],
                    "source": "neo4j",
                    "graph_properties": graph_properties,
                    "graph_neighbors": graph_neighbors,
                },
            }
        )

    return docs


def _variant_entity_documents() -> List[Dict[str, Any]]:
    with get_driver() as driver:
        result = driver.execute_query(
            """
            MATCH (v:Variant)
            OPTIONAL MATCH (v)-[:IN_GENE]->(g:Gene)
            OPTIONAL MATCH (b:Biomarker)-[:HAS_VARIANT]->(v)
            OPTIONAL MATCH (b)-[:ASSOCIATED_WITH_CANCER]->(c:CancerType)
            OPTIONAL MATCH (e:EvidenceItem)-[:ABOUT_BIOMARKER]->(b)
            OPTIONAL MATCH (e)-[:INVOLVES_DRUG]->(d:Drug)
            OPTIONAL MATCH (e)-[:HAS_SOURCE]->(s:Source)
            RETURN
              v.name AS name,
              collect(DISTINCT g.symbol) AS genes,
              collect(DISTINCT b.name) AS biomarkers,
              collect(DISTINCT c.short_name) AS cancer_types,
              collect(DISTINCT d.name) AS drugs,
              collect(DISTINCT e.evidence_id) AS evidence_ids,
              collect(DISTINCT s.citation_id) AS source_citations
            ORDER BY name
            """,
            database_="neo4j",
        )

    docs: List[Dict[str, Any]] = []
    for record in result.records:
        name = record["name"]
        if not name:
            continue

        key = name

        genes = record["genes"] or []
        biomarkers = record["biomarkers"] or []
        cancer_types = record["cancer_types"] or []
        drugs = record["drugs"] or []
        evidence_ids = record["evidence_ids"] or []
        source_citations = record["source_citations"] or []

        # We only store properties that actually exist in the dataset
        graph_properties = {
            "name": name,
        }

        graph_neighbors = {
            "genes": _neighbor_entries("Gene", genes),
            "biomarkers": _neighbor_entries("Biomarker", biomarkers),
            "cancer_types": _neighbor_entries("CancerType", cancer_types),
            "drugs": _neighbor_entries("Drug", drugs),
            "evidence_items": _neighbor_entries("EvidenceItem", evidence_ids),
            "sources": _neighbor_entries("Source", source_citations),
        }

        lines: List[str] = [f"Variant: {name}"]
        if genes:
            lines.append("Gene(s): " + ", ".join(_dedup(genes)))
        if biomarkers:
            lines.append("Biomarkers using this variant: " + ", ".join(_dedup(biomarkers)))
        if cancer_types:
            lines.append("Associated cancer types: " + ", ".join(_dedup(cancer_types)))
        if drugs:
            lines.append("Drugs with evidence for this variant: " + ", ".join(_dedup(drugs)))
        if evidence_ids:
            lines.append("Evidence items: " + ", ".join(_dedup(evidence_ids)))
        if source_citations:
            lines.append("Key sources (citations): " + ", ".join(_dedup(source_citations)))

        doc_id = _make_entity_id("Variant", key)
        docs.append(
            {
                "id": doc_id,
                "text": "\n".join(lines),
                "metadata": {
                    "entity_type": "Variant",
                    "entity_key": key,
                    "labels": ["Variant"],
                    "source": "neo4j",
                    "graph_properties": graph_properties,
                    "graph_neighbors": graph_neighbors,
                },
            }
        )

    return docs


def _cancer_type_entity_documents() -> List[Dict[str, Any]]:
    with get_driver() as driver:
        result = driver.execute_query(
            """
            MATCH (c:CancerType)
            OPTIONAL MATCH (b:Biomarker)-[:ASSOCIATED_WITH_CANCER]->(c)
            OPTIONAL MATCH (b)-[:HAS_VARIANT]->(v:Variant)
            OPTIONAL MATCH (v)-[:IN_GENE]->(g:Gene)
            OPTIONAL MATCH (e:EvidenceItem)-[:ABOUT_BIOMARKER]->(b)
            OPTIONAL MATCH (e)-[:INVOLVES_DRUG]->(d:Drug)
            OPTIONAL MATCH (e)-[:HAS_SOURCE]->(s:Source)
            RETURN
              c.name AS name,
              c.short_name AS short_name,
              c.ncit_id AS ncit_id,
              collect(DISTINCT b.name) AS biomarkers,
              collect(DISTINCT v.name) AS variants,
              collect(DISTINCT g.symbol) AS genes,
              collect(DISTINCT d.name) AS drugs,
              collect(DISTINCT e.evidence_id) AS evidence_ids,
              collect(DISTINCT s.citation_id) AS source_citations
            ORDER BY name
            """,
            database_="neo4j",
        )

    docs: List[Dict[str, Any]] = []
    for record in result.records:
        name = record["name"]
        short_name = record["short_name"]
        if not name and not short_name:
            continue

        key = short_name or name

        ncit_id = record["ncit_id"]

        biomarkers = record["biomarkers"] or []
        variants = record["variants"] or []
        genes = record["genes"] or []
        drugs = record["drugs"] or []
        evidence_ids = record["evidence_ids"] or []
        source_citations = record["source_citations"] or []

        graph_properties = {
            "name": name,
            "short_name": short_name,
            "ncit_id": ncit_id,
        }

        graph_neighbors = {
            "biomarkers": _neighbor_entries("Biomarker", biomarkers),
            "variants": _neighbor_entries("Variant", variants),
            "genes": _neighbor_entries("Gene", genes),
            "drugs": _neighbor_entries("Drug", drugs),
            "evidence_items": _neighbor_entries("EvidenceItem", evidence_ids),
            "sources": _neighbor_entries("Source", source_citations),
        }

        lines: List[str] = [f"Cancer type: {key}"]
        if name and name != key:
            lines.append(f"Full name: {name}")
        if ncit_id:
            lines.append(f"NCIT ID: {ncit_id}")
        if biomarkers:
            lines.append("Associated biomarkers: " + ", ".join(_dedup(biomarkers)))
        if variants:
            lines.append("Associated variants: " + ", ".join(_dedup(variants)))
        if genes:
            lines.append("Genes with evidence in this cancer: " + ", ".join(_dedup(genes)))
        if drugs:
            lines.append("Drugs with evidence in this cancer: " + ", ".join(_dedup(drugs)))
        if evidence_ids:
            lines.append("Evidence items: " + ", ".join(_dedup(evidence_ids)))
        if source_citations:
            lines.append("Key sources (citations): " + ", ".join(_dedup(source_citations)))

        doc_id = _make_entity_id("CancerType", key)
        docs.append(
            {
                "id": doc_id,
                "text": "\n".join(lines),
                "metadata": {
                    "entity_type": "CancerType",
                    "entity_key": key,
                    "labels": ["CancerType"],
                    "source": "neo4j",
                    "graph_properties": graph_properties,
                    "graph_neighbors": graph_neighbors,
                },
            }
        )

    return docs


def _drug_entity_documents() -> List[Dict[str, Any]]:
    with get_driver() as driver:
        result = driver.execute_query(
            """
            MATCH (d:Drug)
            OPTIONAL MATCH (e:EvidenceItem)-[:INVOLVES_DRUG]->(d)
            OPTIONAL MATCH (e)-[:ABOUT_BIOMARKER]->(b:Biomarker)
            OPTIONAL MATCH (b)-[:HAS_VARIANT]->(v:Variant)
            OPTIONAL MATCH (v)-[:IN_GENE]->(g:Gene)
            OPTIONAL MATCH (b)-[:ASSOCIATED_WITH_CANCER]->(c:CancerType)
            OPTIONAL MATCH (e)-[:HAS_SOURCE]->(s:Source)
            RETURN
              d.name AS name,
              d.ncit_id AS ncit_id,
              collect(DISTINCT b.name) AS biomarkers,
              collect(DISTINCT v.name) AS variants,
              collect(DISTINCT g.symbol) AS genes,
              collect(DISTINCT c.short_name) AS cancer_types,
              collect(DISTINCT e.evidence_id) AS evidence_ids,
              collect(DISTINCT s.citation_id) AS source_citations
            ORDER BY name
            """,
            database_="neo4j",
        )

    docs: List[Dict[str, Any]] = []
    for record in result.records:
        name = record["name"]
        if not name:
            continue

        key = name
        ncit_id = record["ncit_id"]

        biomarkers = record["biomarkers"] or []
        variants = record["variants"] or []
        genes = record["genes"] or []
        cancer_types = record["cancer_types"] or []
        evidence_ids = record["evidence_ids"] or []
        source_citations = record["source_citations"] or []

        graph_properties = {
            "name": name,
            "ncit_id": ncit_id,
        }

        graph_neighbors = {
            "biomarkers": _neighbor_entries("Biomarker", biomarkers),
            "variants": _neighbor_entries("Variant", variants),
            "genes": _neighbor_entries("Gene", genes),
            "cancer_types": _neighbor_entries("CancerType", cancer_types),
            "evidence_items": _neighbor_entries("EvidenceItem", evidence_ids),
            "sources": _neighbor_entries("Source", source_citations),
        }

        lines: List[str] = [f"Drug: {name}"]
        if ncit_id:
            lines.append(f"NCIT ID: {ncit_id}")
        if biomarkers:
            lines.append("Biomarkers linked to this drug: " + ", ".join(_dedup(biomarkers)))
        if variants:
            lines.append("Variants with evidence for this drug: " + ", ".join(_dedup(variants)))
        if genes:
            lines.append("Genes implicated in responses to this drug: " + ", ".join(_dedup(genes)))
        if cancer_types:
            lines.append("Cancer types with evidence for this drug: " + ", ".join(_dedup(cancer_types)))
        if evidence_ids:
            lines.append("Evidence items: " + ", ".join(_dedup(evidence_ids)))
        if source_citations:
            lines.append("Key sources (citations): " + ", ".join(_dedup(source_citations)))

        doc_id = _make_entity_id("Drug", key)
        docs.append(
            {
                "id": doc_id,
                "text": "\n".join(lines),
                "metadata": {
                    "entity_type": "Drug",
                    "entity_key": key,
                    "labels": ["Drug"],
                    "source": "neo4j",
                    "graph_properties": graph_properties,
                    "graph_neighbors": graph_neighbors,
                },
            }
        )

    return docs


def _biomarker_entity_documents() -> List[Dict[str, Any]]:
    with get_driver() as driver:
        result = driver.execute_query(
            """
            MATCH (b:Biomarker)
            OPTIONAL MATCH (b)-[:HAS_VARIANT]->(v:Variant)
            OPTIONAL MATCH (v)-[:IN_GENE]->(g:Gene)
            OPTIONAL MATCH (b)-[:ASSOCIATED_WITH_CANCER]->(c:CancerType)
            OPTIONAL MATCH (e:EvidenceItem)-[:ABOUT_BIOMARKER]->(b)
            OPTIONAL MATCH (e)-[:INVOLVES_DRUG]->(d:Drug)
            OPTIONAL MATCH (e)-[:HAS_SOURCE]->(s:Source)
            RETURN
              b.name AS name,
              b.biomarker_type AS biomarker_type,
              collect(DISTINCT g.symbol) AS genes,
              collect(DISTINCT v.name) AS variants,
              collect(DISTINCT c.short_name) AS cancer_types,
              collect(DISTINCT d.name) AS drugs,
              collect(DISTINCT e.evidence_id) AS evidence_ids,
              collect(DISTINCT s.citation_id) AS source_citations
            ORDER BY name
            """,
            database_="neo4j",
        )

    docs: List[Dict[str, Any]] = []
    for record in result.records:
        name = record["name"]
        if not name:
            continue

        key = name
        biomarker_type = record["biomarker_type"]

        genes = record["genes"] or []
        variants = record["variants"] or []
        cancer_types = record["cancer_types"] or []
        drugs = record["drugs"] or []
        evidence_ids = record["evidence_ids"] or []
        source_citations = record["source_citations"] or []

        graph_properties = {
            "name": name,
            "biomarker_type": biomarker_type,
        }

        graph_neighbors = {
            "genes": _neighbor_entries("Gene", genes),
            "variants": _neighbor_entries("Variant", variants),
            "cancer_types": _neighbor_entries("CancerType", cancer_types),
            "drugs": _neighbor_entries("Drug", drugs),
            "evidence_items": _neighbor_entries("EvidenceItem", evidence_ids),
            "sources": _neighbor_entries("Source", source_citations),
        }

        lines: List[str] = [f"Biomarker: {name}"]
        if biomarker_type:
            lines.append(f"Type: {biomarker_type}")
        if genes:
            lines.append("Genes implicated in this biomarker: " + ", ".join(_dedup(genes)))
        if variants:
            lines.append("Variants used in this biomarker: " + ", ".join(_dedup(variants)))
        if cancer_types:
            lines.append("Associated cancer types: " + ", ".join(_dedup(cancer_types)))
        if drugs:
            lines.append("Drugs with evidence for this biomarker: " + ", ".join(_dedup(drugs)))
        if evidence_ids:
            lines.append("Evidence items: " + ", ".join(_dedup(evidence_ids)))
        if source_citations:
            lines.append("Key sources (citations): " + ", ".join(_dedup(source_citations)))

        doc_id = _make_entity_id("Biomarker", key)
        docs.append(
            {
                "id": doc_id,
                "text": "\n".join(lines),
                "metadata": {
                    "entity_type": "Biomarker",
                    "entity_key": key,
                    "labels": ["Biomarker"],
                    "source": "neo4j",
                    "graph_properties": graph_properties,
                    "graph_neighbors": graph_neighbors,
                },
            }
        )

    return docs


def _evidence_item_entity_documents() -> List[Dict[str, Any]]:
    with get_driver() as driver:
        result = driver.execute_query(
            """
            MATCH (e:EvidenceItem)
            OPTIONAL MATCH (e)-[:ABOUT_BIOMARKER]->(b:Biomarker)
            OPTIONAL MATCH (e)-[:INVOLVES_DRUG]->(d:Drug)
            OPTIONAL MATCH (e)-[:HAS_SOURCE]->(s:Source)
            OPTIONAL MATCH (b)-[:HAS_VARIANT]->(v:Variant)
            OPTIONAL MATCH (v)-[:IN_GENE]->(g:Gene)
            OPTIONAL MATCH (b)-[:ASSOCIATED_WITH_CANCER]->(c:CancerType)
            RETURN
              e.evidence_id AS evidence_id,
              e.statement AS statement,
              e.evidence_type AS evidence_type,
              e.evidence_level AS evidence_level,
              collect(DISTINCT b.name) AS biomarkers,
              collect(DISTINCT v.name) AS variants,
              collect(DISTINCT g.symbol) AS genes,
              collect(DISTINCT d.name) AS drugs,
              collect(DISTINCT c.short_name) AS cancer_types,
              collect(DISTINCT s.citation_id) AS source_citations
            ORDER BY evidence_id
            """,
            database_="neo4j",
        )

    docs: List[Dict[str, Any]] = []
    for record in result.records:
        evidence_id = record["evidence_id"]
        if not evidence_id:
            continue

        key = evidence_id
        statement = record["statement"]
        evidence_type = record["evidence_type"]
        evidence_level = record["evidence_level"]

        biomarkers = record["biomarkers"] or []
        variants = record["variants"] or []
        genes = record["genes"] or []
        drugs = record["drugs"] or []
        cancer_types = record["cancer_types"] or []
        source_citations = record["source_citations"] or []

        graph_properties = {
            "evidence_id": evidence_id,
            "statement": statement,
            "evidence_type": evidence_type,
            "evidence_level": evidence_level,
        }

        graph_neighbors = {
            "biomarkers": _neighbor_entries("Biomarker", biomarkers),
            "variants": _neighbor_entries("Variant", variants),
            "genes": _neighbor_entries("Gene", genes),
            "drugs": _neighbor_entries("Drug", drugs),
            "cancer_types": _neighbor_entries("CancerType", cancer_types),
            "sources": _neighbor_entries("Source", source_citations),
        }

        lines: List[str] = [f"Evidence item {evidence_id}"]
        if statement:
            lines.append(f"Statement: {statement}")
        if evidence_type:
            lines.append(f"Type: {evidence_type}")
        if evidence_level:
            lines.append(f"Evidence level: {evidence_level}")
        if biomarkers:
            lines.append("Biomarkers: " + ", ".join(_dedup(biomarkers)))
        if variants:
            lines.append("Variants: " + ", ".join(_dedup(variants)))
        if genes:
            lines.append("Genes: " + ", ".join(_dedup(genes)))
        if drugs:
            lines.append("Drugs: " + ", ".join(_dedup(drugs)))
        if cancer_types:
            lines.append("Cancer types: " + ", ".join(_dedup(cancer_types)))
        if source_citations:
            lines.append("Sources (citations): " + ", ".join(_dedup(source_citations)))

        doc_id = _make_entity_id("EvidenceItem", key)
        docs.append(
            {
                "id": doc_id,
                "text": "\n".join(lines),
                "metadata": {
                    "entity_type": "EvidenceItem",
                    "entity_key": key,
                    "labels": ["EvidenceItem"],
                    "source": "neo4j",
                    "graph_properties": graph_properties,
                    "graph_neighbors": graph_neighbors,
                },
            }
        )

    return docs


def _source_entity_documents() -> List[Dict[str, Any]]:
    with get_driver() as driver:
        result = driver.execute_query(
            """
            MATCH (s:Source)
            OPTIONAL MATCH (e:EvidenceItem)-[:HAS_SOURCE]->(s)
            OPTIONAL MATCH (e)-[:ABOUT_BIOMARKER]->(b:Biomarker)
            OPTIONAL MATCH (e)-[:INVOLVES_DRUG]->(d:Drug)
            OPTIONAL MATCH (b)-[:HAS_VARIANT]->(v:Variant)
            OPTIONAL MATCH (v)-[:IN_GENE]->(g:Gene)
            OPTIONAL MATCH (b)-[:ASSOCIATED_WITH_CANCER]->(c:CancerType)
            RETURN
              s.source_id AS source_id,
              s.source_type AS source_type,
              s.citation_id AS citation_id,
              s.title AS title,
              collect(DISTINCT e.evidence_id) AS evidence_ids,
              collect(DISTINCT b.name) AS biomarkers,
              collect(DISTINCT v.name) AS variants,
              collect(DISTINCT g.symbol) AS genes,
              collect(DISTINCT d.name) AS drugs,
              collect(DISTINCT c.short_name) AS cancer_types
            ORDER BY coalesce(citation_id, source_id)
            """,
            database_="neo4j",
        )

    docs: List[Dict[str, Any]] = []
    for record in result.records:
        source_id = record["source_id"]
        citation_id = record["citation_id"]
        title = record["title"]
        source_type = record["source_type"]

        # choose a stable key: prefer citation_id, then source_id
        key = citation_id or source_id
        if not key:
            continue

        evidence_ids = record["evidence_ids"] or []
        biomarkers = record["biomarkers"] or []
        variants = record["variants"] or []
        genes = record["genes"] or []
        drugs = record["drugs"] or []
        cancer_types = record["cancer_types"] or []

        graph_properties = {
            "source_id": source_id,
            "citation_id": citation_id,
            "title": title,
            "source_type": source_type,
        }

        graph_neighbors = {
            "evidence_items": _neighbor_entries("EvidenceItem", evidence_ids),
            "biomarkers": _neighbor_entries("Biomarker", biomarkers),
            "variants": _neighbor_entries("Variant", variants),
            "genes": _neighbor_entries("Gene", genes),
            "drugs": _neighbor_entries("Drug", drugs),
            "cancer_types": _neighbor_entries("CancerType", cancer_types),
        }

        label = title or source_id or "(untitled source)"

        lines: List[str] = [f"Source: {label}"]
        if citation_id:
            lines.append(f"Citation ID: {citation_id}")
        if source_type:
            lines.append(f"Source type: {source_type}")
        if evidence_ids:
            lines.append("Evidence items: " + ", ".join(_dedup(evidence_ids)))
        if biomarkers:
            lines.append("Biomarkers: " + ", ".join(_dedup(biomarkers)))
        if variants:
            lines.append("Variants: " + ", ".join(_dedup(variants)))
        if genes:
            lines.append("Genes: " + ", ".join(_dedup(genes)))
        if drugs:
            lines.append("Drugs: " + ", ".join(_dedup(drugs)))
        if cancer_types:
            lines.append("Cancer types: " + ", ".join(_dedup(cancer_types)))

        doc_id = _make_entity_id("Source", key)
        docs.append(
            {
                "id": doc_id,
                "text": "\n".join(lines),
                "metadata": {
                    "entity_type": "Source",
                    "entity_key": key,
                    "labels": ["Source"],
                    "source": "neo4j",
                    "graph_properties": graph_properties,
                    "graph_neighbors": graph_neighbors,
                },
            }
        )

    return docs


def make_entity_documents() -> List[Dict[str, Any]]:
    """
    Build generic entity-level documents ("cards") for the main node labels:
      - Gene
      - Variant
      - CancerType
      - Drug
      - Biomarker
      - EvidenceItem
      - Source

    Each document follows the shape:

        {
          "id": "entity:gene:egfr",
          "text": "...",
          "metadata": {
            "entity_type": "Gene",
            "entity_key": "EGFR",
            "labels": ["Gene"],
            "source": "neo4j",
            "graph_properties": {...},
            "graph_neighbors": {...}
          }
        }
    """
    docs: List[Dict[str, Any]] = []

    docs.extend(_gene_entity_documents())
    docs.extend(_variant_entity_documents())
    docs.extend(_cancer_type_entity_documents())
    docs.extend(_drug_entity_documents())
    docs.extend(_biomarker_entity_documents())
    docs.extend(_evidence_item_entity_documents())
    docs.extend(_source_entity_documents())

    return docs


if __name__ == "__main__":
    # Tiny manual test / preview
    print("=== Biomarker documents (legacy) ===")
    biomarker_docs = make_biomarker_documents()
    print(f"Generated {len(biomarker_docs)} biomarker documents.")

    print("\n=== Entity-level documents (new) ===")
    entity_docs = make_entity_documents()
    print(f"Generated {len(entity_docs)} entity documents.")
    for d in entity_docs[:5]:
        print("\nID:", d["id"])
        print(d["text"])
        print("Metadata:", d["metadata"])
