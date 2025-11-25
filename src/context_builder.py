# src/context_builder.py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence


# ---------------------------------------------------------------------------
# Context model: entities, chunks, and full hybrid context
# ---------------------------------------------------------------------------

# Optional helpers for "source" field in ContextChunk.
# Using constants avoids magic strings spread across the codebase.
CONTEXT_SOURCE_ENTITY_CARD = "entity_card"
CONTEXT_SOURCE_NEIGHBORS_SUMMARY = "neighbors_summary"
CONTEXT_SOURCE_NEIGHBOR_CARD = "neighbor_card"
CONTEXT_SOURCE_OTHER = "other"


@dataclass
class ContextEntityRef:
    """
    Lightweight reference to an entity used in a context.

    This is intentionally decoupled from the underlying storage (Neo4j, JSONL).
    It is built from entity documents (e.g. entity_documents.jsonl) and/or
    graph nodes but only keeps the minimal identifying information needed
    by context builders and strategies.
    """

    # High-level type, e.g. "Gene", "Variant", "Biomarker", "CancerType", "Drug".
    entity_type: str

    # Human-readable key or primary identifier, e.g. "EGFR", "BRAF V600E".
    entity_key: str

    # Optional global id, usually aligned with the entity document id,
    # e.g. "entity:gene:egfr".
    entity_id: Optional[str] = None

    # Optional Neo4j labels or other classification tags.
    labels: Optional[Sequence[str]] = None

    # Free-form extra info (e.g. graph_properties, source system, etc.).
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ContextChunk:
    """
    A single piece of text included in the LLM context.

    Examples:
    - The full entity card for the focus entity.
    - A short summary of its graph neighbors.
    - One or more neighbor entity cards.
    """

    # Optional identifier of the chunk (often the entity doc id, when applicable).
    id: Optional[str]

    # Optional human-readable title used when formatting context for the LLM.
    title: Optional[str]

    # The actual text that will be injected into the LLM context.
    body: str

    # Logical source of this chunk, e.g. "entity_card", "neighbors_summary".
    source: str = CONTEXT_SOURCE_OTHER

    # Optional score (e.g. from ranking / retrieval). Not used yet for LOCAL
    # but kept for future hybrid/embedding-based context builders.
    score: Optional[float] = None

    # Free-form metadata for debugging or downstream tooling.
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class HybridContext:
    """
    Full hybrid context assembled for a question.

    For LOCAL queries in Sprint 14, this will typically contain:
    - A single focus entity (in focus_entities).
    - One "focus entity card" chunk.
    - One "neighbors summary" chunk.
    - Optionally a few neighbor entity card chunks.
    """

    # Original user question.
    question: str

    # One or more entities that the context is centered around.
    focus_entities: List[ContextEntityRef] = field(default_factory=list)

    # Ordered list of context chunks to feed into the LLM.
    chunks: List[ContextChunk] = field(default_factory=list)

    # Debug / diagnostics (e.g. how focus entity was chosen, fallbacks, etc.).
    debug: Dict[str, Any] = field(default_factory=dict)
