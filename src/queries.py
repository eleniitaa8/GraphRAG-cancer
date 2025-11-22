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


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Query the GraphRAG Cancer Neo4j database.")
    parser.add_argument("--list-genes", action="store_true", help="List all genes.")
    parser.add_argument("--list-cancers", action="store_true", help="List all cancer types.")
    parser.add_argument("--gene", type=str, help="Show drugs/evidence for a given gene symbol (e.g. EGFR)")

    args = parser.parse_args()

    if args.list_genes:
        _print_genes()

    if args.list_cancers:
        _print_cancers()

    if args.gene:
        _print_drugs_for_gene(args.gene)

    if not (args.list_genes or args.list_cancers or args.gene):
        parser.print_help()
