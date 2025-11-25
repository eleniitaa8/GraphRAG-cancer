# tests/test_documents_entities.py

import pytest

from src.documents import make_biomarker_documents, make_entity_documents


def test_make_biomarker_documents_shape():
    docs = make_biomarker_documents()
    assert isinstance(docs, list)

    if not docs:
        pytest.skip("No biomarker documents found (empty graph)")

    doc = docs[0]
    assert "id" in doc
    assert "text" in doc
    assert "metadata" in doc
    assert doc["metadata"].get("entity") == "biomarker"


def test_make_entity_documents_basic_shape():
    docs = make_entity_documents()
    assert isinstance(docs, list)

    if not docs:
        pytest.skip("No entity documents found (empty graph)")

    doc = docs[0]
    assert "id" in doc
    assert "text" in doc
    assert "metadata" in doc

    meta = doc["metadata"]
    assert "entity_type" in meta
    assert "entity_key" in meta
    assert "graph_properties" in meta
    assert "graph_neighbors" in meta

    assert doc["id"].startswith("entity:")
