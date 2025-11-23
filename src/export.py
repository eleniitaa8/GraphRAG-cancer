# src/export.py
"""
Export graph-derived 'documents' to JSONL for later use in RAG pipelines.

Example usage (from project root):

    python -m src.export --biomarkers-out data/exports/biomarker_documents.jsonl
"""

import json
from pathlib import Path
from typing import List, Dict, Any
import argparse

from .documents import make_biomarker_documents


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export graph documents to JSONL.")
    parser.add_argument(
        "--biomarkers-out",
        type=str,
        help="Path to write biomarker documents JSONL (e.g. data/exports/biomarker_documents.jsonl)",
    )

    args = parser.parse_args()

    if args.biomarkers_out:
        export_biomarker_documents(args.biomarkers_out)
    else:
        parser.print_help()
