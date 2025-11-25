# src/export.py
"""
Export graph-derived 'documents' to JSONL for later use in RAG pipelines.

Example usage (from project root):

    python -m src.export --biomarkers-out data/exports/biomarker_documents.jsonl
    python -m src.export --entities-out data/exports/entity_documents.jsonl
"""

import json
from pathlib import Path
from typing import List, Dict, Any
import argparse

from .documents import make_biomarker_documents, make_entity_documents


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def export_biomarker_documents(out_path: str) -> None:
    docs = make_biomarker_documents()
    path = Path(out_path)
    _write_jsonl(path, docs)
    print(f"✅ Wrote {len(docs)} biomarker documents to {path}")


def export_entity_documents(out_path: str) -> None:
    """
    Export generic entity-level documents ("cards") for all main node types.
    """
    docs = make_entity_documents()
    path = Path(out_path)
    _write_jsonl(path, docs)
    print(f"✅ Wrote {len(docs)} entity documents to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export graph documents to JSONL.")
    parser.add_argument(
        "--biomarkers-out",
        type=str,
        help="Path to write biomarker documents JSONL (e.g. data/exports/biomarker_documents.jsonl)",
    )
    parser.add_argument(
        "--entities-out",
        type=str,
        help="Path to write generic entity documents JSONL (e.g. data/exports/entity_documents.jsonl)",
    )

    args = parser.parse_args()

    did_something = False
    if args.biomarkers_out:
        export_biomarker_documents(args.biomarkers_out)
        did_something = True

    if args.entities_out:
        export_entity_documents(args.entities_out)
        did_something = True

    if not did_something:
        parser.print_help()
