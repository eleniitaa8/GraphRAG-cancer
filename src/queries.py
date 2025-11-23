# src/queries.py
"""
High-level query helpers for the GraphRAG Cancer Neo4j graph.

You can also run this module directly as a tiny CLI, e.g.:

    python -m src.queries --list-genes
    python -m src.queries --list-cancers
    python -m src.queries --gene EGFR
"""

from typing import List, Dict, Any
from .db import get_driver


def get_all_genes() -> List[Dict[str, Any]]:
    """Return all genes with basic info."""
    with get_driver() as driver:
        result = driver.execute_query(
            """
            MATCH (g:Gene)
            RETURN g.symbol AS symbol,
                   g.name   AS name,
                   g.hgnc_id AS hgnc_id
            ORDER BY symbol
            """,
            database_="neo4j",
        )

    return [
        {
            "symbol": record["symbol"],
            "name": record["name"],
            "hgnc_id": record["hgnc_id"],
        }
        for record in result.records
    ]


def get_all_cancer_types() -> List[Dict[str, Any]]:
    """Return all cancer types with basic info."""
    with get_driver() as driver:
        result = driver.execute_query(
            """
            MATCH (c:CancerType)
            RETURN c.name       AS cancer_type,
                   c.short_name AS short_name,
                   c.ncit_id    AS ncit_id
            ORDER BY cancer_type
            """,
            database_="neo4j",
        )

    return [
        {
            "cancer_type": record["cancer_type"],
            "short_name": record["short_name"],
            "ncit_id": record["ncit_id"],
        }
        for record in result.records
    ]


def get_drugs_for_gene(gene_symbol: str) -> List[Dict[str, Any]]:
    """
    Given a gene symbol (e.g. 'EGFR'), return variants, biomarkers,
    drugs and evidence statements connected to that gene.
    """
    with get_driver() as driver:
        result = driver.execute_query(
            """
            MATCH (g:Gene {symbol: $gene_symbol})
                  <-[:IN_GENE]-(v:Variant)
                  <-[:HAS_VARIANT]-(b:Biomarker)
                  <-[:ABOUT_BIOMARKER]-(e:EvidenceItem)
                  -[:INVOLVES_DRUG]->(d:Drug)
            RETURN g.symbol AS gene,
                   v.name   AS variant,
                   b.name   AS biomarker,
                   collect(DISTINCT d.name) AS drugs,
                   collect(DISTINCT e.statement) AS evidence
            ORDER BY variant
            """,
            gene_symbol=gene_symbol,
            database_="neo4j",
        )

    return [
        {
            "gene": record["gene"],
            "variant": record["variant"],
            "biomarker": record["biomarker"],
            "drugs": list(record["drugs"]),
            "evidence": list(record["evidence"]),
        }
        for record in result.records
    ]


def get_biomarker_summaries() -> List[Dict[str, Any]]:
    """
    Return one row per biomarker with its cancer types, drugs and evidence.
    This is a nice structure to later turn into 'documents' for RAG.
    """
    with get_driver() as driver:
        result = driver.execute_query(
            """
            MATCH (b:Biomarker)
            OPTIONAL MATCH (b)-[:ASSOCIATED_WITH_CANCER]->(c:CancerType)
            OPTIONAL MATCH (b)<-[:ABOUT_BIOMARKER]-(e:EvidenceItem)-[:INVOLVES_DRUG]->(d:Drug)
            RETURN b.name AS biomarker,
                   b.biomarker_type AS biomarker_type,
                   collect(DISTINCT c.short_name) AS cancer_types,
                   collect(DISTINCT d.name) AS drugs,
                   collect(DISTINCT e.statement) AS evidence_statements
            ORDER BY biomarker
            """,
            database_="neo4j",
        )

    summaries: List[Dict[str, Any]] = []
    for record in result.records:
        summaries.append(
            {
                "biomarker": record["biomarker"],
                "biomarker_type": record["biomarker_type"],
                "cancer_types": list(record["cancer_types"]),
                "drugs": list(record["drugs"]),
                "evidence_statements": list(record["evidence_statements"]),
            }
        )

    return summaries

def get_sources_for_biomarker(biomarker_name: str) -> Dict[str, Any] | None:
    """
    Return evidence + source info for a given biomarker name.

    Structure:
        {
          "biomarker_name": str,
          "evidence_ids": [str, ...],
          "sources": [
            {
              "source_id": str | None,
              "source_type": str | None,
              "citation_id": str | None,
              "title": str | None,
            },
            ...
          ],
        }
    """
    driver = get_driver()
    with driver.session() as session:
        result = session.run(
            """
            MATCH (b:Biomarker {name: $biomarker_name})
            OPTIONAL MATCH (e:EvidenceItem)-[:ABOUT_BIOMARKER]->(b)
            OPTIONAL MATCH (e)-[:HAS_SOURCE]->(s:Source)
            WITH b,
                 collect(DISTINCT e) AS evidence_items,
                 collect(DISTINCT s) AS source_nodes
            RETURN
              b.name AS biomarker_name,
              [ev IN evidence_items WHERE ev IS NOT NULL | ev.evidence_id] AS evidence_ids,
              [sn IN source_nodes WHERE sn IS NOT NULL |
                 {
                   source_id:   sn.source_id,
                   source_type: sn.source_type,
                   citation_id: sn.citation_id,
                   title:       sn.title
                 }
              ] AS sources
            """,
            biomarker_name=biomarker_name,
        )
        record = result.single()
        if not record or record["biomarker_name"] is None:
            return None

        return {
            "biomarker_name": record["biomarker_name"],
            "evidence_ids": record["evidence_ids"] or [],
            "sources": record["sources"] or [],
        }


def get_sources_for_drug(drug_name: str) -> Dict[str, Any] | None:
    """
    Return evidence + source info for a given drug name.

    Structure:
        {
          "drug_name": str,
          "evidence_ids": [str, ...],
          "sources": [ {..same as above..}, ... ],
        }
    """
    driver = get_driver()
    with driver.session() as session:
        result = session.run(
            """
            MATCH (d:Drug {name: $drug_name})
            OPTIONAL MATCH (e:EvidenceItem)-[:INVOLVES_DRUG]->(d)
            OPTIONAL MATCH (e)-[:HAS_SOURCE]->(s:Source)
            WITH d,
                 collect(DISTINCT e) AS evidence_items,
                 collect(DISTINCT s) AS source_nodes
            RETURN
              d.name AS drug_name,
              [ev IN evidence_items WHERE ev IS NOT NULL | ev.evidence_id] AS evidence_ids,
              [sn IN source_nodes WHERE sn IS NOT NULL |
                 {
                   source_id:   sn.source_id,
                   source_type: sn.source_type,
                   citation_id: sn.citation_id,
                   title:       sn.title
                 }
              ] AS sources
            """,
            drug_name=drug_name,
        )
        record = result.single()
        if not record or record["drug_name"] is None:
            return None

        return {
            "drug_name": record["drug_name"],
            "evidence_ids": record["evidence_ids"] or [],
            "sources": record["sources"] or [],
        }

# ---- Tiny CLI for quick testing -------------------------------------------------

def _print_genes():
    genes = get_all_genes()
    if not genes:
        print("No genes found.")
        return

    print("Genes:")
    for g in genes:
        print(f" - {g['symbol']}: {g['name']} (HGNC: {g['hgnc_id']})")


def _print_cancers():
    cancers = get_all_cancer_types()
    if not cancers:
        print("No cancer types found.")
        return

    print("Cancer types:")
    for c in cancers:
        print(f" - {c['cancer_type']} ({c['short_name']}) [NCIT: {c['ncit_id']}]")

def _print_drugs_for_gene(symbol: str):
    rows = get_drugs_for_gene(symbol)
    if not rows:
        print(f"No drugs/evidence found for gene {symbol}.")
        return

    print(f"Drugs and evidence for gene {symbol}:")
    for row in rows:
        print(f"\nVariant:   {row['variant']}")
        print(f"Biomarker: {row['biomarker']}")
        print("Drugs:")
        for d in row["drugs"]:
            print(f"  - {d}")
        print("Evidence:")
        for ev in row["evidence"]:
            print(f"  - {ev}")

def _print_biomarkers():
    summaries = get_biomarker_summaries()
    if not summaries:
        print("No biomarkers found.")
        return

    print("Biomarker summaries:")
    for s in summaries:
        print(f"\nBiomarker: {s['biomarker']} ({s['biomarker_type']})")
        print("Cancer types:")
        for ct in s["cancer_types"]:
            print(f"  - {ct}")
        print("Drugs:")
        for d in s["drugs"]:
            print(f"  - {d}")
        print("Evidence:")
        for ev in s["evidence_statements"]:
            print(f"  - {ev}")

def print_sources_for_biomarker(biomarker_name: str) -> None:
    info = get_sources_for_biomarker(biomarker_name)
    if info is None:
        print(f"No biomarker found with name '{biomarker_name}'.")
        return

    print(f"Sources for biomarker: {info['biomarker_name']}")
    print(f"  Evidence items: {', '.join(info['evidence_ids']) or 'none'}")
    print()

    sources = info["sources"]
    if not sources:
        print("  No sources linked to this biomarker.")
        return

    for idx, s in enumerate(sources, start=1):
        label = s.get("title") or s.get("source_id") or "(untitled source)"
        stype = s.get("source_type") or "unknown"
        cit = s.get("citation_id")
        print(f"{idx}. {label}")
        print(f"     type: {stype}")
        if cit:
            print(f"     citation_id: {cit}")
        sid = s.get("source_id")
        if sid:
            print(f"     source_id: {sid}")
        print()


def print_sources_for_drug(drug_name: str) -> None:
    info = get_sources_for_drug(drug_name)
    if info is None:
        print(f"No drug found with name '{drug_name}'.")
        return

    print(f"Sources for drug: {info['drug_name']}")
    print(f"  Evidence items: {', '.join(info['evidence_ids']) or 'none'}")
    print()

    sources = info["sources"]
    if not sources:
        print("  No sources linked to this drug.")
        return

    for idx, s in enumerate(sources, start=1):
        label = s.get("title") or s.get("source_id") or "(untitled source)"
        stype = s.get("source_type") or "unknown"
        cit = s.get("citation_id")
        print(f"{idx}. {label}")
        print(f"     type: {stype}")
        if cit:
            print(f"     citation_id: {cit}")
        sid = s.get("source_id")
        if sid:
            print(f"     source_id: {sid}")
        print()


def list_sources(limit: int = 50) -> None:
    """
    Simple listing of Source nodes for quick inspection.
    """
    driver = get_driver()
    with driver.session() as session:
        result = session.run(
            """
            MATCH (s:Source)
            RETURN
              s.source_id   AS source_id,
              s.source_type AS source_type,
              s.citation_id AS citation_id,
              s.title       AS title
            ORDER BY coalesce(s.citation_id, s.source_id) ASC
            LIMIT $limit
            """,
            limit=limit,
        )

        print("Sources (up to", limit, "):")
        for record in result:
            source_id = record["source_id"]
            source_type = record["source_type"] or "unknown"
            citation_id = record["citation_id"]
            title = record["title"] or "(no title)"

            line = f"- {title}"
            if citation_id:
                line += f" [citation_id={citation_id}]"
            line += f" (source_type={source_type}, source_id={source_id})"
            print(line)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Query the GraphRAG Cancer Neo4j database.")
    parser.add_argument("--list-genes", action="store_true", help="List all genes.")
    parser.add_argument("--list-cancers", action="store_true", help="List all cancer types.")
    parser.add_argument("--gene", type=str, help="Show drugs/evidence for a given gene symbol (e.g. EGFR)")
    parser.add_argument("--list-biomarkers", action="store_true", help="List biomarker summaries (cancers, drugs, evidence).")
    parser.add_argument("--list-sources", action="store_true", help="List Source/Publication nodes currently in the graph.")
    parser.add_argument("--biomarker-sources", help='Show sources/publications for a biomarker, e.g. "EGFR L858R".')
    parser.add_argument("--drug-sources", type=str, help='Show sources/publications for a drug, e.g. "Erlotinib".')


    args = parser.parse_args()

    if args.list_genes:
        _print_genes()

    if args.list_cancers:
        _print_cancers()

    if args.gene:
        _print_drugs_for_gene(args.gene)

    if args.list_biomarkers:
        _print_biomarkers()

    if args.list_sources:
        list_sources()

    if args.biomarker_sources:
        print_sources_for_biomarker(args.biomarker_sources)
        
    if args.drug_sources:
        print_sources_for_drug(args.drug_sources)

    if not (args.list_genes or args.list_cancers or args.gene):
        parser.print_help()
