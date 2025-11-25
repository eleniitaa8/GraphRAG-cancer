# tests/test_embeddings_load.py

import json
from pathlib import Path

import pytest

from src.embeddings import load_documents


def test_load_documents_basic(tmp_path: Path):
    path = tmp_path / "docs.jsonl"

    rows = [
        # Explicit id + text
        {"id": "doc1", "text": "Hello world", "foo": 123},
        # No id, should fallback to line number
        {"text": "Second document", "bar": "baz"},
    ]

    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row))
            f.write("\n")

    docs = load_documents(str(path))
    assert len(docs) == 2

    d1, d2 = docs

    # First document keeps its id and stores other fields as metadata
    assert d1.id == "doc1"
    assert d1.text == "Hello world"
    # 'id' is also present in metadata because we only strip text-like fields
    assert d1.metadata["id"] == "doc1"
    assert d1.metadata["foo"] == 123

    # Second document gets line number as id (2)
    assert d2.id == "2"
    assert d2.text == "Second document"
    assert d2.metadata["bar"] == "baz"


def test_load_documents_missing_text_raises(tmp_path: Path):
    path = tmp_path / "bad_docs.jsonl"

    with path.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"id": "no_text_here"}) + "\n")

    with pytest.raises(ValueError):
        load_documents(str(path))
