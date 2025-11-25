# src/context_builder.py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .query_types import QueryIntent
from .entity_index import EntityDocIndex, load_entity_index


# ---------------------------------------------------------------------------
# Context model: entities, chunks, and full hybrid context
# ---------------------------------------------------------------------------

# Optional helpers for "source" field in ContextChunk.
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
    - Optionally a few neighbor entity card chunks in future sprints.
    """

    # Original user question.
    question: str

    # One or more entities that the context is centered around.
    focus_entities: List[ContextEntityRef] = field(default_factory=list)

    # Ordered list of context chunks to feed into the LLM.
    chunks: List[ContextChunk] = field(default_factory=list)

    # Debug / diagnostics (e.g. how focus entity was chosen, fallbacks, etc.).
    debug: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# LOCAL context builder (entity cards + graph_neighbors)
# ---------------------------------------------------------------------------

# Priority to choose a focus entity from QueryIntent.entities.
# (intent_key, entity_type_in_docs)
_FOCUS_ENTITY_PRIORITY: List[Tuple[str, str]] = [
    ("biomarker", "Biomarker"),
    ("gene", "Gene"),
    ("variant", "Variant"),
    ("cancer_type", "CancerType"),
    ("drug", "Drug"),
]

# Pretty names for neighbor sections in the summary.
_NEIGHBOR_SECTION_TITLES: Dict[str, str] = {
    "genes": "Genes",
    "variants": "Variants",
    "biomarkers": "Biomarkers",
    "cancer_types": "Cancer types",
    "drugs": "Drugs",
    "evidence_items": "Evidence items",
    "sources": "Sources / publications",
}


def _ensure_entity_index(entity_index: Optional[EntityDocIndex]) -> EntityDocIndex:
    """
    Convenience helper: either return the provided index or lazily load
    the default index from disk.

    This keeps build_local_entity_context usable from simple scripts/tests
    without needing an explicit index, while strategies can pass a cached one.
    """
    if entity_index is not None:
        return entity_index
    return load_entity_index()


def _choose_focus_candidate(intent: QueryIntent) -> Optional[Dict[str, str]]:
    """
    Choose a focus entity candidate from the intent's entities map
    using the _FOCUS_ENTITY_PRIORITY ordering.

    Returns:
        {
          "intent_key": "...",          # e.g. "gene"
          "entity_type": "...",         # e.g. "Gene"
          "entity_key": "...",          # e.g. "EGFR"
        }
        or None if no candidate found.
    """
    entities = intent.get("entities") or {}
    for intent_key, entity_type in _FOCUS_ENTITY_PRIORITY:
        values = entities.get(intent_key) or []
        if not values:
            continue
        # For Sprint 14 we just take the first mention.
        entity_key = values[0]
        if entity_key:
            return {
                "intent_key": intent_key,
                "entity_type": entity_type,
                "entity_key": entity_key,
            }
    return None


def _build_focus_entity_ref(doc: Dict[str, Any]) -> ContextEntityRef:
    metadata = doc.get("metadata") or {}
    return ContextEntityRef(
        entity_type=metadata.get("entity_type") or "",
        entity_key=metadata.get("entity_key") or "",
        entity_id=doc.get("id"),
        labels=metadata.get("labels"),
        extra={
            "source": metadata.get("source"),
            "graph_properties": metadata.get("graph_properties"),
        },
    )


def _build_focus_card_chunk(doc: Dict[str, Any]) -> ContextChunk:
    metadata = doc.get("metadata") or {}
    entity_type = metadata.get("entity_type") or "Entity"
    entity_key = metadata.get("entity_key") or ""
    title = f"Focus entity card: {entity_type} {entity_key}".strip()
    return ContextChunk(
        id=doc.get("id"),
        title=title,
        body=doc.get("text") or "",
        source=CONTEXT_SOURCE_ENTITY_CARD,
        metadata={
            "entity_type": entity_type,
            "entity_key": entity_key,
        },
    )


def _build_neighbors_summary_chunk(
    doc: Dict[str, Any],
    *,
    max_neighbor_cards_per_type: int,
) -> Optional[ContextChunk]:
    metadata = doc.get("metadata") or {}
    graph_neighbors = metadata.get("graph_neighbors") or {}
    if not isinstance(graph_neighbors, dict) or not graph_neighbors:
        return None

    lines: List[str] = [
        "Related entities derived from the knowledge graph:",
        "",
    ]

    neighbors_present = False

    for neighbor_key, title in _NEIGHBOR_SECTION_TITLES.items():
        entries = graph_neighbors.get(neighbor_key) or []
        if not entries:
            continue

        # Each entry is expected to be {"key": ..., "id": ...}
        names: List[str] = []
        for entry in entries[:max_neighbor_cards_per_type]:
            name = entry.get("key")
            if name:
                names.append(name)

        if not names:
            continue

        neighbors_present = True
        lines.append(f"{title}: " + ", ".join(names))

    if not neighbors_present:
        return None

    body = "\n".join(lines)
    return ContextChunk(
        id=None,
        title="Graph-derived related entities",
        body=body,
        source=CONTEXT_SOURCE_NEIGHBORS_SUMMARY,
        metadata={
            "graph_neighbors": graph_neighbors,
        },
    )


def build_local_entity_context(
    intent: QueryIntent,
    entity_index: Optional[EntityDocIndex] = None,
    *,
    max_neighbor_cards_per_type: int = 3,
) -> Tuple[HybridContext, Dict[str, Any]]:
    """
    Build a hybrid context for a LOCAL question, based on a single focus entity.

    - Chooses a focus entity from intent.entities using a fixed priority
      (biomarker -> gene -> variant -> cancer_type -> drug).
    - Resolves it to an entity card via the EntityDocIndex.
    - Builds:
        * a focus entity card chunk
        * a graph-neighbors summary chunk (using pre-serialized neighbors)
    - Returns:
        (HybridContext, debug_info)

    The debug_info dict always contains at least a 'status' field:
        - "ok"
        - "no_focus_entity"
        - "no_entity_doc"
    """
    index = _ensure_entity_index(entity_index)

    raw_question = intent.get("raw_question") or ""
    debug_info: Dict[str, Any] = {
        "status": "ok",
        "focus": None,
    }

    # 1) Choose focus candidate from intent.
    candidate = _choose_focus_candidate(intent)
    if candidate is None:
        debug_info["status"] = "no_focus_entity"
        debug_info["reason"] = "no_entities_in_intent"
        context = HybridContext(
            question=raw_question,
            focus_entities=[],
            chunks=[],
            debug=debug_info,
        )
        return context, debug_info

    debug_info["focus_candidate"] = candidate

    entity_type = candidate["entity_type"]
    entity_key = candidate["entity_key"]

    # 2) Lookup entity doc in the index.
    doc = index.get_by_entity(entity_type, entity_key)
    if doc is None:
        debug_info["status"] = "no_entity_doc"
        debug_info["reason"] = "no_entity_doc_for_candidate"
        debug_info["focus"] = {
            "entity_type": entity_type,
            "entity_key": entity_key,
        }
        context = HybridContext(
            question=raw_question,
            focus_entities=[],
            chunks=[],
            debug=debug_info,
        )
        return context, debug_info

    # 3) Build ContextEntityRef for the focus entity.
    focus_ref = _build_focus_entity_ref(doc)

    # 4) Build focus card chunk.
    focus_chunk = _build_focus_card_chunk(doc)

    # 5) Build neighbors summary chunk (if we have graph_neighbors).
    neighbors_chunk = _build_neighbors_summary_chunk(
        doc,
        max_neighbor_cards_per_type=max_neighbor_cards_per_type,
    )

    chunks: List[ContextChunk] = [focus_chunk]
    if neighbors_chunk is not None:
        chunks.append(neighbors_chunk)

    # Optional extra debug info.
    metadata = doc.get("metadata") or {}
    graph_neighbors = metadata.get("graph_neighbors") or {}
    graph_neighbor_counts = {
        k: len(v or []) for k, v in graph_neighbors.items()
    }

    debug_info["status"] = "ok"
    debug_info["focus"] = {
        "entity_type": focus_ref.entity_type,
        "entity_key": focus_ref.entity_key,
        "entity_id": focus_ref.entity_id,
    }
    debug_info["graph_neighbor_counts"] = graph_neighbor_counts

    context = HybridContext(
        question=raw_question,
        focus_entities=[focus_ref],
        chunks=chunks,
        debug=debug_info,
    )
    return context, debug_info


# ---------------------------------------------------------------------------
# Formatting: turn HybridContext into a single string for LOCAL queries
# ---------------------------------------------------------------------------


def format_hybrid_context_for_local(context: HybridContext) -> str:
    """
    Turn a HybridContext into a single context string suitable to pass into
    generate_answer_with_usage for LOCAL queries.

    Structure (roughly):

        You are an oncology research assistant...
        User question: ...

        === FOCUS ENTITY ===
        <focus card>

        === RELATED ENTITIES (GRAPH) ===
        <neighbors summary>

        === OTHER CONTEXT ===
        <any additional chunks>

    This is intentionally generic so we can reuse the same pattern in other
    strategies later.
    """
    lines: List[str] = []

    # Instruction header for the LLM (LOCAL-specific).
    lines.append(
        "You are an oncology research assistant. "
        "You will answer a LOCAL question about a specific biomarker, gene, "
        "variant, cancer type, or drug."
    )
    lines.append(
        "Use the context below (focus entity card plus graph-derived related "
        "entities) to provide a concise, educational explanation."
    )
    lines.append(
        "Do not provide treatment recommendations or patient-specific medical "
        "advice. If something is unclear or not covered by the context, state "
        "the limitations explicitly."
    )
    lines.append("")
    lines.append(f"User question: {context.question}")
    lines.append("")

    # Render chunks with section headers based on source.
    for chunk in context.chunks:
        if chunk.source == CONTEXT_SOURCE_ENTITY_CARD:
            header = chunk.title or "FOCUS ENTITY"
        elif chunk.source == CONTEXT_SOURCE_NEIGHBORS_SUMMARY:
            header = chunk.title or "RELATED ENTITIES (GRAPH)"
        elif chunk.source == CONTEXT_SOURCE_NEIGHBOR_CARD:
            header = chunk.title or "NEIGHBOR ENTITY"
        else:
            header = chunk.title or "CONTEXT"

        lines.append(f"=== {header} ===")
        if chunk.body:
            lines.append(chunk.body.strip())
        else:
            lines.append("(no content)")
        lines.append("")

    return "\n".join(lines).strip()
