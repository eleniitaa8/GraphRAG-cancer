# src/ingest_civic.py
"""
Ingest a subset of CIViC evidence into the Neo4j oncology graph.

Usage (from project root, with .venv active):

    python -m src.ingest_civic --genes EGFR,BRAF --first 50
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Tuple

from neo4j import Driver

from .db import get_driver
from .civic_api import fetch_evidence_for_symbol


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest CIViC evidence items into Neo4j."
    )
    parser.add_argument(
        "--genes",
        type=str,
        required=True,
        help="Comma-separated list of gene symbols, e.g. EGFR,BRAF",
    )
    parser.add_argument(
        "--first",
        type=int,
        default=50,
        help="Max number of evidence items to fetch per gene (default: 50).",
    )
    return parser.parse_args()


def normalize_gene_list(genes_arg: str) -> List[str]:
    return [g.strip().upper() for g in genes_arg.split(",") if g.strip()]


def extract_variant_name(gene_symbol: str, mp_name: str | None) -> str | None:
    """
    Very simple heuristic:
    - If molecular profile name starts with "EGFR " or "BRAF ", take the rest as variant.
      EGFR L858R        -> L858R
      EGFR T790M        -> T790M
      EGFR Exon 19 ...  -> Exon 19 ...
    - Otherwise, return None (we still ingest Biomarker and EvidenceItem).
    """
    if not mp_name:
        return None

    prefix = f"{gene_symbol} "
    if mp_name.startswith(prefix):
        rest = mp_name[len(prefix) :].strip()
        return rest or None

    return None


def build_therapy_params(therapies: List[Dict[str, Any]] | None) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    for t in therapies or []:
        name = t.get("name")
        if not name:
            continue
        result.append(
            {
                "name": name,
                "ncit_id": t.get("ncitId"),
            }
        )
    return result


def build_source_params(source: Dict[str, Any] | None) -> Dict[str, Any] | None:
    """
    Normalize CIViC source information into a stable set of parameters.

    We try to build a stable source_id using (in order of preference):
      - citationId  (e.g. PubMed id)
      - ascoAbstractId
      - pmcId

    If none of these are present, we return None and skip creating a Source node.
    """
    if not source:
        return None

    citation_id = source.get("citationId")
    asco_id = source.get("ascoAbstractId")
    pmc_id = source.get("pmcId")
    source_type = source.get("sourceType")
    title = source.get("title")

    source_id: str | None = None
    if citation_id:
        # CIViC citationId is often a PubMed id; we prefix to keep it explicit
        source_id = f"CIVIC:CIT:{citation_id}"
    elif asco_id:
        source_id = f"CIVIC:ASCO:{asco_id}"
    elif pmc_id:
        source_id = f"PMC:{pmc_id}"

    # If we still don't have a stable id, skip
    if not source_id:
        return None

    return {
        "source_id": source_id,
        "source_type": source_type,
        "citation_id": citation_id,
        "asco_abstract_id": asco_id,
        "pmc_id": pmc_id,
        "title": title,
    }


def _merge_civic_evidence(tx, params: Dict[str, Any]) -> Dict[str, int]:
    """
    Single write transaction for one CIViC evidence item.

    We create/merge:
      - Gene
      - Variant (named after the molecular profile)
      - Biomarker (molecularProfile)
      - CancerType (disease)
      - EvidenceItem
      - Drug (therapies)
      - Source (publication/abstract)
      - Relationships between them

    All nodes/relationships that originate from CIViC are tagged with source='CIViC'.
    """
    cypher = """
    // Gene
    MERGE (g:Gene {symbol: $gene_symbol})
      ON CREATE SET g.name   = $gene_symbol,
                    g.source = 'CIViC'

    // Biomarker (molecular profile)
    MERGE (b:Biomarker {name: $biomarker_name})
      ON CREATE SET b.biomarker_type = 'molecular_profile',
                    b.source         = 'CIViC'
      SET  b.biomarker_type = coalesce(b.biomarker_type, 'molecular_profile')

    // Variant node corresponding to this molecular profile
    // (e.g. "EGFR L858R", "EGFR Exon 19 Deletion", "BRAF V600E")
    MERGE (v:Variant {name: $biomarker_name})
      ON CREATE SET v.variant_type = 'unspecified',
                    v.source       = 'CIViC'

    MERGE (v)-[r1:IN_GENE]->(g)
      ON CREATE SET r1.source = 'CIViC'

    MERGE (b)-[r2:HAS_VARIANT]->(v)
      ON CREATE SET r2.source = 'CIViC'

    // Disease as CancerType (DOID-first where available)
    FOREACH (_ IN CASE WHEN $disease_doid IS NOT NULL THEN [1] ELSE [] END |
      MERGE (c:CancerType {doid: $disease_doid})
        ON CREATE SET c.name       = $disease_name,
                      c.short_name = $disease_display_name,
                      c.source     = 'CIViC'
        SET c.name       = coalesce(c.name, $disease_name),
            c.short_name = coalesce(c.short_name, $disease_display_name)
    )
    FOREACH (_ IN CASE WHEN $disease_doid IS NULL THEN [1] ELSE [] END |
      MERGE (c:CancerType {name: $disease_name})
        ON CREATE SET c.doid       = $disease_doid,
                      c.short_name = $disease_display_name,
                      c.source     = 'CIViC'
        SET c.doid       = coalesce(c.doid, $disease_doid),
            c.short_name = coalesce(c.short_name, $disease_display_name)
    )

    MERGE (b)-[r3:ASSOCIATED_WITH_CANCER]->(c)
      ON CREATE SET r3.source = 'CIViC'

    // EvidenceItem
    MERGE (e:EvidenceItem {evidence_id: $evidence_id})
      ON CREATE SET e.source = 'CIViC'
      SET e.statement          = $description,
          e.evidence_type      = $evidence_type,
          e.evidence_level     = $evidence_level,
          e.evidence_rating    = $evidence_rating,
          e.evidence_direction = $evidence_direction,
          e.significance       = $significance,
          e.status             = $status

    MERGE (e)-[r4:ABOUT_BIOMARKER]->(b)
      ON CREATE SET r4.source = 'CIViC'

    MERGE (e)-[r5:IN_DISEASE]->(c)
      ON CREATE SET r5.source = 'CIViC'

    // Therapies as Drugs + optional Source node
    WITH e,
         $therapies AS therapies,
         $source_id AS source_id,
         $source_type AS source_type,
         $source_citation_id AS source_citation_id,
         $source_asco_abstract_id AS source_asco_abstract_id,
         $source_pmc_id AS source_pmc_id,
         $source_title AS source_title

    // Optional Source node and HAS_SOURCE relationship
    FOREACH (_ IN CASE WHEN source_id IS NULL THEN [] ELSE [1] END |
      MERGE (s:Source {source_id: source_id})
        ON CREATE SET s.source_type       = source_type,
                      s.citation_id       = source_citation_id,
                      s.asco_abstract_id  = source_asco_abstract_id,
                      s.pmc_id            = source_pmc_id,
                      s.title             = source_title,
                      s.source            = 'CIViC'
        SET s.source_type      = coalesce(s.source_type, source_type),
            s.citation_id      = coalesce(s.citation_id, source_citation_id),
            s.asco_abstract_id = coalesce(s.asco_abstract_id, source_asco_abstract_id),
            s.pmc_id           = coalesce(s.pmc_id, source_pmc_id),
            s.title            = coalesce(s.title, source_title)
      MERGE (e)-[rs:HAS_SOURCE]->(s)
        ON CREATE SET rs.source = 'CIViC'
    )

    // After FOREACH, reintroduce variables for the next step
    WITH e, therapies

    // Now handle therapies as Drugs (NCIT-first where available)
    UNWIND therapies AS th
      FOREACH (_ IN CASE WHEN th.ncit_id IS NOT NULL THEN [1] ELSE [] END |
        MERGE (d:Drug {ncit_id: th.ncit_id})
          ON CREATE SET d.name   = th.name,
                        d.source = 'CIViC'
          SET d.name = coalesce(d.name, th.name)
      )
      FOREACH (_ IN CASE WHEN th.ncit_id IS NULL THEN [1] ELSE [] END |
        MERGE (d:Drug {name: th.name})
          ON CREATE SET d.ncit_id = th.ncit_id,
                        d.source  = 'CIViC'
          SET d.ncit_id = coalesce(d.ncit_id, th.ncit_id)
      )
      MERGE (e)-[r6:INVOLVES_DRUG]->(d)
        ON CREATE SET r6.source = 'CIViC'
    """

    result = tx.run(cypher, **params)
    summary = result.consume()
    return {
        "nodes_created": summary.counters.nodes_created,
        "relationships_created": summary.counters.relationships_created,
    }


def ingest_evidence_for_gene(
    driver: Driver,
    gene_symbol: str,
    first: int,
) -> Tuple[int, int, int]:
    """
    Fetch CIViC evidence items for a gene symbol and ingest them into Neo4j.

    Returns:
        (num_evidence_items_ingested, nodes_created, relationships_created)
    """
    items = fetch_evidence_for_symbol(gene_symbol, first=first)
    if not items:
        print(f"[{gene_symbol}] No CIViC evidence items returned.")
        return 0, 0, 0

    total_nodes = 0
    total_rels = 0
    ingested = 0

    # For basic per-gene stats
    biomarkers_seen: set[str] = set()
    diseases_seen: set[str] = set()
    drugs_seen: set[str] = set()

    with driver.session() as session:
        for ei in items:
            disease = ei.get("disease") or {}
            disease_name = disease.get("name")
            if not disease_name:
                # Skip weird evidence items without a disease
                continue

            mp = ei.get("molecularProfile") or {}
            mp_name = mp.get("name") or f"{gene_symbol} biomarker"

            therapies = ei.get("therapies") or []

            source = ei.get("source") or {}
            source_params = build_source_params(source)

            # Update basic stats sets
            biomarkers_seen.add(mp_name)
            diseases_seen.add(disease_name)
            for t in therapies:
                t_name = t.get("name")
                if t_name:
                    drugs_seen.add(t_name)

            params: Dict[str, Any] = {
                "gene_symbol": gene_symbol,
                "biomarker_name": mp_name,
                # variant_name is currently unused in Cypher, but we keep it
                # in case we want to reintroduce a different Variant naming.
                "variant_name": extract_variant_name(gene_symbol, mp_name),
                "disease_name": disease_name,
                "disease_doid": disease.get("doid"),
                "disease_display_name": disease.get("displayName"),
                "evidence_id": str(ei.get("id")),
                "description": ei.get("description"),
                "evidence_type": ei.get("evidenceType"),
                "evidence_level": ei.get("evidenceLevel"),
                "evidence_rating": ei.get("evidenceRating"),
                "evidence_direction": ei.get("evidenceDirection"),
                "significance": ei.get("significance"),
                "status": ei.get("status"),
                "therapies": build_therapy_params(therapies),
                "source_id": (source_params["source_id"] if source_params else None),
                "source_type": (source_params["source_type"] if source_params else None),
                "source_citation_id": (
                    source_params["citation_id"] if source_params else None
                ),
                "source_asco_abstract_id": (
                    source_params["asco_abstract_id"] if source_params else None
                ),
                "source_pmc_id": (source_params["pmc_id"] if source_params else None),
                "source_title": (source_params["title"] if source_params else None),
            }

            stats = session.execute_write(_merge_civic_evidence, params)
            total_nodes += stats["nodes_created"]
            total_rels += stats["relationships_created"]
            ingested += 1

    # Basic log line per gene
    print(
        f"[{gene_symbol}] CIViC stats: "
        f"{ingested} evidence items, "
        f"{len(biomarkers_seen)} biomarkers, "
        f"{len(diseases_seen)} diseases, "
        f"{len(drugs_seen)} drugs."
    )

    return ingested, total_nodes, total_rels



def main() -> None:
    args = parse_args()
    gene_symbols = normalize_gene_list(args.genes)

    driver = get_driver()

    grand_total_ei = 0
    grand_total_nodes = 0
    grand_total_rels = 0

    for symbol in gene_symbols:
        print(f"\n=== Ingesting CIViC evidence for {symbol} ===")
        num_ei, nodes_created, rels_created = ingest_evidence_for_gene(
            driver, symbol, first=args.first
        )
        print(
            f"[{symbol}] evidence items ingested: {num_ei} "
            f"(nodes created: {nodes_created}, "
            f"relationships created: {rels_created})"
        )
        grand_total_ei += num_ei
        grand_total_nodes += nodes_created
        grand_total_rels += rels_created

    print(
        f"\nDone. Total evidence items: {grand_total_ei}, "
        f"nodes created: {grand_total_nodes}, "
        f"relationships created: {grand_total_rels}"
    )


if __name__ == "__main__":
    main()
