# tests/test_entity_index.py
from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.entity_index import EntityDocIndex, load_entity_index


def _find_entity_docs_path() -> Path:
    env_path = os.getenv("ENTITY_DOCS_PATH")
    if env_path:
        return Path(env_path)
    return Path("data/exports/entity_documents.jsonl")


def test_load_entity_index_basic():
    path = _find_entity_docs_path()
    if not path.exists():
        pytest.skip(f"Entity docs not found at {path}; run export to generate entity_documents.jsonl.")

    index = load_entity_index(str(path))

    # Should have some docs and the internal structures should be dicts.
    assert isinstance(index, EntityDocIndex)
    assert isinstance(index.by_id, dict)
    assert index.by_id, "Expected at least one entity document in the index."

    # Take an arbitrary doc and, if it has (entity_type, entity_key),
    # verify that get_by_entity finds the same document.
    sample_doc = next(iter(index.by_id.values()))
    metadata = sample_doc.get("metadata") or {}
    entity_type = metadata.get("entity_type")
    entity_key = metadata.get("entity_key")

    if entity_type and entity_key:
        doc2 = index.get_by_entity(entity_type, entity_key)
        assert doc2 is sample_doc
