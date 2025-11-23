# src/documents.py
"""
Utilities to build RAG-ready 'documents' from the oncology Neo4j graph.

For now we focus on biomarker-centric documents.
"""

from typing import List, Dict, Any
from .queries import get_biomarker_summaries, get_sources_for_biomarker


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


if __name__ == "__main__":
    # Tiny manual test
    docs = make_biomarker_documents()
    print(f"Generated {len(docs)} biomarker documents.")
    for d in docs:
        print("\nID:", d["id"])
        print(d["text"])
        print("Metadata:", d["metadata"])
