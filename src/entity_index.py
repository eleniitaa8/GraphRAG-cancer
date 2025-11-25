# src/entity_index.py
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple


# Default path for entity documents; can be overridden via ENV.
DEFAULT_ENTITY_DOCS_PATH = os.getenv("ENTITY_DOCS_PATH") or "data/exports/entity_documents.jsonl"


def _normalize_entity_type(entity_type: str) -> str:
    """
    Normalize an entity type for indexing / lookup.

    We expect values like "Gene", "Variant", "Biomarker", "CancerType", "Drug",
    but we treat this case-insensitively.
    """
    return entity_type.strip().lower()


def _normalize_entity_key(key: str) -> str:
    """
    Normalize an entity key for indexing / lookup.

    For example:
      - "EGFR" -> "egfr"
      - "BRAF V600E" -> "braf v600e"
    """
    return key.strip().lower()


@dataclass
class EntityDocIndex:
    """
    In-memory index for entity documents built from entity_documents.jsonl.

    Two main lookup paths are supported:
      - by_id:         "entity:gene:egfr"
      - by (type, key): ("gene", "egfr")
    """

    by_id: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    by_type_and_key: Dict[Tuple[str, str], Dict[str, Any]] = field(default_factory=dict)

    def get_by_id(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """Return the raw document dict for a given ID, or None if missing."""
        return self.by_id.get(doc_id)

    def get_by_entity(self, entity_type: str, entity_key: str) -> Optional[Dict[str, Any]]:
        """
        Return the raw document dict for (entity_type, entity_key), or None.

        Both arguments are normalized (lowercased and stripped).
        """
        et = _normalize_entity_type(entity_type)
        ek = _normalize_entity_key(entity_key)
        return self.by_type_and_key.get((et, ek))

    def all_docs(self) -> Iterable[Dict[str, Any]]:
        """Iterate over all indexed documents."""
        return self.by_id.values()


def load_entity_index(path: Optional[str] = None) -> EntityDocIndex:
    """
    Load entity documents from a JSONL file into an EntityDocIndex.

    Each line of the file is expected to be a JSON object with:
        - id: str
        - text: str
        - metadata: {
            "entity_type": str,
            "entity_key": str,
            ...
          }

    Args:
        path: Optional explicit path to the JSONL file. If not provided,
              uses ENV ENTITY_DOCS_PATH or the DEFAULT_ENTITY_DOCS_PATH.

    Returns:
        EntityDocIndex populated with all documents that have at least an 'id'.
        Documents missing (entity_type, entity_key) are still indexed by id.
    """
    effective_path = Path(path or DEFAULT_ENTITY_DOCS_PATH)

    if not effective_path.exists():
        raise FileNotFoundError(f"Entity documents file not found at: {effective_path}")

    index = EntityDocIndex()

    with effective_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                doc = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Failed to parse JSON in entity docs file at line {line_no}: {exc}"
                ) from exc

            doc_id = doc.get("id")
            if not doc_id:
                # We skip malformed docs without IDs.
                # This keeps the index robust even if some lines are incomplete.
                continue

            index.by_id[doc_id] = doc

            metadata = doc.get("metadata") or {}
            entity_type = metadata.get("entity_type")
            entity_key = metadata.get("entity_key")

            if entity_type and entity_key:
                et = _normalize_entity_type(entity_type)
                ek = _normalize_entity_key(entity_key)
                index.by_type_and_key[(et, ek)] = doc

    return index


__all__ = [
    "EntityDocIndex",
    "load_entity_index",
]
