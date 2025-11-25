# src/context_builder.py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Set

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

# New sources for Sprint 15 (RELATIONAL / EXPLORATORY / future GraphRAG)
CONTEXT_SOURCE_PATHS_SUMMARY = "paths_summary"
CONTEXT_SOURCE_EXPLORATORY_NEIGHBORHOOD = "exploratory_neighborhood"
CONTEXT_SOURCE_GRAPH_EVIDENCE = "graph_evidence"
CONTEXT_SOURCE_DOC_SUMMARY = "doc_summary"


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
# Shared helpers
# ---------------------------------------------------------------------------

def _ensure_entity_index(entity_index: Optional[EntityDocIndex]) -> EntityDocIndex:
    """
    Convenience helper: either return the provided index or lazily load
    the default index from disk.

    This keeps context builders usable from simple scripts/tests
    without needing an explicit index, while strategies can pass a cached one.
    """
    if entity_index is not None:
        return entity_index
    return load_entity_index()


def _header_for_chunk(
    chunk: ContextChunk,
    *,
    default_entity_label: str,
    default_neighbors_label: str,
    default_neighbor_card_label: str,
    default_other_label: str,
    default_paths_label: Optional[str] = None,
) -> str:
    """
    Map a ContextChunk to a human-readable section header, with
    strategy-specific defaults for LOCAL / RELATIONAL / EXPLORATORY.
    """
    if chunk.source == CONTEXT_SOURCE_ENTITY_CARD:
        return chunk.title or default_entity_label
    if chunk.source == CONTEXT_SOURCE_NEIGHBORS_SUMMARY:
        return chunk.title or default_neighbors_label
    if chunk.source == CONTEXT_SOURCE_NEIGHBOR_CARD:
        return chunk.title or default_neighbor_card_label
    if chunk.source == CONTEXT_SOURCE_PATHS_SUMMARY:
        return chunk.title or (default_paths_label or "PATH-BASED GRAPH SUMMARY")
    if chunk.source == CONTEXT_SOURCE_EXPLORATORY_NEIGHBORHOOD:
        return chunk.title or "GRAPH NEIGHBORHOOD"
    if chunk.source == CONTEXT_SOURCE_GRAPH_EVIDENCE:
        return chunk.title or "GRAPH EVIDENCE (CIViC / KG)"
    if chunk.source == CONTEXT_SOURCE_DOC_SUMMARY:
        return chunk.title or "DOCUMENT CONTEXT"
    return chunk.title or default_other_label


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
        # For Sprint 14/Sprint 15 we just take the first mention.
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
# RELATIONAL context builder (paths + entity cards)
# ---------------------------------------------------------------------------

# Mapping from RELATIONAL TypedEntity.kind -> entity_type used in docs/index
_RELATIONAL_KIND_TO_ENTITY_TYPE: Dict[str, str] = {
    "biomarker": "Biomarker",
    "gene": "Gene",
    "variant": "Variant",
    "cancer_type": "CancerType",
    "drug": "Drug",
}


def _primary_label_from_labels(labels: Sequence[str]) -> str:
    labs = list(labels)
    if not labs:
        return "Node"
    preferred = ["Biomarker", "Variant", "Gene", "CancerType", "Drug", "EvidenceItem", "Source"]
    for p in preferred:
        if p in labs:
            return p
    return sorted(labs)[0]


def _node_display_name_for_paths(label: str, props: Dict[str, Any]) -> str:
    """
    Choose a human-readable name for a node, based on its label and properties.
    Mirrors the heuristics used in the RELATIONAL strategy.
    """
    candidates: List[str] = []
    if label == "Gene":
        candidates = ["symbol", "name"]
    elif label in ("Biomarker", "Variant"):
        candidates = ["name", "symbol"]
    elif label in ("CancerType", "Drug"):
        candidates = ["name"]
    elif label == "EvidenceItem":
        candidates = ["evidence_id", "id", "civic_id", "name"]
    elif label == "Source":
        candidates = ["title", "name", "citation_id"]

    for key in candidates:
        val = props.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if val is not None and not isinstance(val, (dict, list)):
            return str(val)

    for key in ["name", "symbol", "id"]:
        val = props.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if val is not None and not isinstance(val, (dict, list)):
            return str(val)

    return f"{label}"


def _collect_node_names_by_label_from_paths(paths: Sequence[Any]) -> Dict[str, Set[str]]:
    """
    Scan all paths and collect sets of display names per label, for summary sections.
    """
    by_label: Dict[str, Set[str]] = {}
    for path in paths:
        nodes = getattr(path, "nodes", None)
        if nodes is None:
            continue
        for node in nodes:
            labels = list(getattr(node, "labels", []))
            primary = _primary_label_from_labels(labels)
            props = dict(node)
            name = _node_display_name_for_paths(primary, props)
            by_label.setdefault(primary, set()).add(name)
    return by_label


def _format_example_paths_for_context(
    paths: Sequence[Any],
    max_examples: int = 3,
) -> List[str]:
    """
    Turn a few paths into human-readable strings like:
      [Biomarker] EGFR L858R -> [EvidenceItem] CIVIC_123 -> [Drug] Osimertinib
    """
    lines: List[str] = []
    for i, path in enumerate(list(paths)[:max_examples], start=1):
        nodes = getattr(path, "nodes", None)
        if not nodes:
            continue
        segments: List[str] = []
        for node in nodes:
            label = _primary_label_from_labels(list(getattr(node, "labels", [])))
            props = dict(node)
            name = _node_display_name_for_paths(label, props)
            segments.append(f"[{label}] {name}")
        if segments:
            lines.append(f"{i}. " + " -> ".join(segments))
    return lines


def build_relational_context_from_paths(
    question: str,
    roles_info: Dict[str, Any],
    paths: Sequence[Any],
    entity_index: Optional[EntityDocIndex] = None,
    *,
    max_entity_cards_per_type: int = 3,
    max_example_paths: int = 3,
) -> Tuple[HybridContext, Dict[str, Any]]:
    """
    Build a HybridContext for RELATIONAL queries from a set of Neo4j paths.

    Expected structure of roles_info:
        {
          "origins": [{"kind": "...", "name": "..."}, ...],
          "targets": [{"kind": "...", "name": "..."}, ...],
          "strategy": "shortest_path" | "k_hop_paths" | "neighborhood" | ...,
          "max_hops": int,
        }

    This function:
      - Summarizes the paths into a "paths summary" chunk.
      - Adds entity-card chunks for key entities (when docs are available).
      - Returns (HybridContext, debug_info).
    """
    index = _ensure_entity_index(entity_index)
    paths_list = list(paths or [])

    origins_info: List[Dict[str, Any]] = list(roles_info.get("origins") or [])
    targets_info: List[Dict[str, Any]] = list(roles_info.get("targets") or [])

    strategy = roles_info.get("strategy") or "shortest_path"
    max_hops = roles_info.get("max_hops")

    origin_desc = ", ".join(
        f"{o.get('kind', '?')}='{o.get('name', '')}'" for o in origins_info
    ) or "None"
    target_desc = ", ".join(
        f"{t.get('kind', '?')}='{t.get('name', '')}'" for t in targets_info
    ) or "None"

    by_label = _collect_node_names_by_label_from_paths(paths_list)
    label_counts = {label: len(names) for label, names in by_label.items()}

    debug: Dict[str, Any] = {
        "status": "ok",
        "num_paths": len(paths_list),
        "roles": {
            "origins": origins_info,
            "targets": targets_info,
        },
        "strategy": strategy,
        "max_hops": max_hops,
        "label_counts": label_counts,
    }

    # ---- Build path summary chunk (text) ---- #
    lines: List[str] = []
    lines.append("Relational graph explanation (path-based backend)")
    lines.append("")
    lines.append(f"- Strategy used: {strategy}")
    if max_hops is not None:
        lines.append(f"- Max hops:     {max_hops}")
    lines.append(f"- Paths found:  {len(paths_list)}")
    lines.append(f"- Origins:      {origin_desc}")
    lines.append(f"- Targets:      {target_desc or 'None (discovery mode)'}")
    lines.append("")

    def _section(title: str, label: str) -> None:
        vals = sorted(by_label.get(label, []))
        if vals:
            lines.append(f"**{title} ({len(vals)})**")
            for v in vals:
                lines.append(f"- {v}")
            lines.append("")

    _section("Biomarkers", "Biomarker")
    _section("Genes", "Gene")
    _section("Variants", "Variant")
    _section("Cancer types", "CancerType")
    _section("Drugs", "Drug")

    evid = sorted(by_label.get("EvidenceItem", []))
    if evid:
        lines.append(f"**Evidence items ({len(evid)})**")
        for e in evid:
            lines.append(f"- {e}")
        lines.append("")

    sources = sorted(by_label.get("Source", []))
    if sources:
        lines.append(f"**Sources ({len(sources)})**")
        for s in sources:
            lines.append(f"- {s}")
        lines.append("")

    example_paths = _format_example_paths_for_context(paths_list, max_examples=max_example_paths)
    if example_paths:
        lines.append("**Example graph paths**")
        for line in example_paths:
            lines.append(f"- {line}")
        lines.append("")

    lines.append(
        "Note: this section describes the raw graph structure only; "
        "the final user-facing answer should summarize key relationships "
        "and evidence in plain language."
    )

    path_summary_chunk = ContextChunk(
        id=None,
        title="Path-based graph summary",
        body="\n".join(lines),
        source=CONTEXT_SOURCE_PATHS_SUMMARY,
        metadata={
            "strategy": strategy,
            "max_hops": max_hops,
            "num_paths": len(paths_list),
        },
    )

    chunks: List[ContextChunk] = [path_summary_chunk]
    focus_entities: List[ContextEntityRef] = []

    # ---- Add entity cards for origins/targets (when entity docs are available) ---- #
    used_doc_ids: Set[str] = set()
    label_card_counts: Dict[str, int] = {}

    def _add_doc_as_card(doc: Dict[str, Any]) -> None:
        doc_id = doc.get("id")
        if doc_id and doc_id in used_doc_ids:
            return
        metadata = doc.get("metadata") or {}
        entity_type = metadata.get("entity_type") or "Entity"
        # Enforce per-type limit
        count = label_card_counts.get(entity_type, 0)
        if count >= max_entity_cards_per_type:
            return
        chunks.append(_build_focus_card_chunk(doc))
        used_doc_ids.add(doc_id)
        label_card_counts[entity_type] = count + 1

    # Origins and targets (these become focus_entities when possible)
    for group in (origins_info, targets_info):
        for item in group:
            kind = (item.get("kind") or "").lower()
            name = item.get("name") or ""
            entity_type = _RELATIONAL_KIND_TO_ENTITY_TYPE.get(kind)
            if not entity_type or not name:
                continue
            doc = index.get_by_entity(entity_type, name)
            if not doc:
                continue
            ref = _build_focus_entity_ref(doc)
            # Avoid duplicates by entity_id
            if all(ref.entity_id != existing.entity_id for existing in focus_entities):
                focus_entities.append(ref)
            _add_doc_as_card(doc)

    debug["entity_cards"] = [
        {
            "entity_type": ref.entity_type,
            "entity_key": ref.entity_key,
            "entity_id": ref.entity_id,
        }
        for ref in focus_entities
    ]

    context = HybridContext(
        question=question,
        focus_entities=focus_entities,
        chunks=chunks,
        debug=debug,
    )
    return context, debug


# ---------------------------------------------------------------------------
# EXPLORATORY context builder (focus + neighborhood)
# ---------------------------------------------------------------------------

def _format_neighbor_list_section(
    title: str,
    entries: List[Dict[str, Any]],
) -> List[str]:
    if not entries:
        return []
    lines: List[str] = []
    lines.append(title)
    lines.append("-" * len(title))
    for e in entries:
        name = e.get("name") or "<unnamed>"
        id_ = e.get("id")
        if id_:
            lines.append(f"- {name} (ID: {id_})")
        else:
            lines.append(f"- {name}")
    lines.append("")
    return lines


def _format_evidence_items_section_for_exploratory(
    evidence_items: List[Dict[str, Any]],
    max_examples: int = 3,
) -> List[str]:
    if not evidence_items:
        return []
    lines: List[str] = []
    title = "Evidence items in neighborhood"
    lines.append(title)
    lines.append("-" * len(title))
    total = len(evidence_items)
    lines.append(f"- Total evidence items: {total}")
    examples = evidence_items[:max_examples]
    if examples:
        lines.append("")
        lines.append(f"Example evidence ({min(max_examples, total)}):")
        for e in examples:
            eid = e.get("id")
            props = e.get("props", {}) or {}
            statement = e.get("summary") or props.get("statement") or "<no summary>"
            if eid:
                lines.append(f"- [{eid}] {statement}")
            else:
                lines.append(f"- {statement}")
    lines.append("")
    return lines


def build_exploratory_context_from_neighborhood(
    question: str,
    focus_entry: Dict[str, Any],
    neighborhood: Dict[str, Any],
    entity_index: Optional[EntityDocIndex] = None,
    *,
    max_entity_cards_per_type: int = 2,  # reserved for future use
) -> Tuple[HybridContext, Dict[str, Any]]:
    """
    Build a HybridContext for EXPLORATORY queries from a precomputed neighborhood.

    Inputs:
      - question: original user question.
      - focus_entry: neighborhood["focus"] from exploratory backend.
      - neighborhood: dict with keys "genes", "variants", "biomarkers",
        "cancer_types", "drugs", "evidence_items", "sources".
      - entity_index: optional EntityDocIndex for pulling a focus entity card.

    For now this:
      - Builds a focus entity ref and (doc-backed or synthetic) focus card chunk.
      - Builds a neighborhood summary chunk listing neighbors by type.
    """
    index = _ensure_entity_index(entity_index)

    focus_label = focus_entry.get("label") or "Entity"
    focus_name = focus_entry.get("name") or "<unknown>"
    focus_id = focus_entry.get("id")
    focus_props = focus_entry.get("props") or {}
    focus_warning = focus_entry.get("warning")

    # Focus entity ref (even if we don't have a doc)
    focus_ref = ContextEntityRef(
        entity_type=str(focus_label),
        entity_key=str(focus_name),
        entity_id=str(focus_id) if focus_id is not None else None,
        labels=focus_entry.get("labels"),
        extra={"props": focus_props},
    )

    # Try to get an entity card from the index
    doc = index.get_by_entity(focus_label, focus_name)
    if doc:
        focus_chunk = _build_focus_card_chunk(doc)
        focus_chunk.title = f"Focus entity card: {focus_label} {focus_name}".strip()
    else:
        # Synthetic focus description
        lines: List[str] = []
        lines.append(f"{focus_label}: {focus_name}")
        if focus_warning:
            lines.append("")
            lines.append(focus_warning)
        summary = focus_entry.get("summary")
        if summary:
            lines.append("")
            lines.append(summary)
        if focus_props:
            lines.append("")
            lines.append("Key properties:")
            for k in sorted(focus_props.keys()):
                v = focus_props[k]
                if v is None:
                    continue
                lines.append(f"- {k}: {v}")
        focus_chunk = ContextChunk(
            id=None,
            title=f"Focus entity: {focus_label} {focus_name}".strip(),
            body="\n".join(lines),
            source=CONTEXT_SOURCE_ENTITY_CARD,
            metadata={"synthetic": True},
        )

    # Neighborhood summary
    n_genes = neighborhood.get("genes") or []
    n_variants = neighborhood.get("variants") or []
    n_biomarkers = neighborhood.get("biomarkers") or []
    n_cancer_types = neighborhood.get("cancer_types") or []
    n_drugs = neighborhood.get("drugs") or []
    n_evidence = neighborhood.get("evidence_items") or []
    n_sources = neighborhood.get("sources") or []

    lines_nb: List[str] = []
    lines_nb.append("Graph neighborhood around the focus entity.")
    lines_nb.append("")
    lines_nb.extend(_format_neighbor_list_section("Related genes", n_genes))
    lines_nb.extend(_format_neighbor_list_section("Related variants", n_variants))
    lines_nb.extend(_format_neighbor_list_section("Related biomarkers", n_biomarkers))
    lines_nb.extend(_format_neighbor_list_section("Related cancer types", n_cancer_types))
    lines_nb.extend(_format_neighbor_list_section("Related drugs", n_drugs))
    lines_nb.extend(_format_evidence_items_section_for_exploratory(n_evidence))
    lines_nb.extend(_format_neighbor_list_section("Sources", n_sources))

    has_neighbors = any(
        neighborhood.get(key)
        for key in [
            "genes",
            "variants",
            "biomarkers",
            "cancer_types",
            "drugs",
            "evidence_items",
            "sources",
        ]
    )
    if not has_neighbors:
        lines_nb.append(
            "No additional neighbors (genes, variants, biomarkers, cancer types, "
            "drugs, evidence, sources) were found within the given hop radius of "
            "the focus entity in the current graph."
        )

    neighborhood_chunk = ContextChunk(
        id=None,
        title="Exploratory graph neighborhood",
        body="\n".join(lines_nb),
        source=CONTEXT_SOURCE_EXPLORATORY_NEIGHBORHOOD,
        metadata={
            "counts": {
                "genes": len(n_genes),
                "variants": len(n_variants),
                "biomarkers": len(n_biomarkers),
                "cancer_types": len(n_cancer_types),
                "drugs": len(n_drugs),
                "evidence_items": len(n_evidence),
                "sources": len(n_sources),
            }
        },
    )

    debug: Dict[str, Any] = {
        "status": "ok",
        "focus": {
            "label": focus_label,
            "name": focus_name,
            "id": focus_id,
            "warning": focus_warning,
        },
        "neighbor_counts": neighborhood_chunk.metadata.get("counts", {}),
    }

    context = HybridContext(
        question=question,
        focus_entities=[focus_ref],
        chunks=[focus_chunk, neighborhood_chunk],
        debug=debug,
    )
    return context, debug


# ---------------------------------------------------------------------------
# Formatting: turn HybridContext into strings for different backends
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
        header = _header_for_chunk(
            chunk,
            default_entity_label="FOCUS ENTITY",
            default_neighbors_label="RELATED ENTITIES (GRAPH)",
            default_neighbor_card_label="NEIGHBOR ENTITY",
            default_other_label="CONTEXT",
            default_paths_label=None,
        )
        lines.append(f"=== {header} ===")
        if chunk.body:
            lines.append(chunk.body.strip())
        else:
            lines.append("(no content)")
        lines.append("")

    return "\n".join(lines).strip()


def format_hybrid_context_for_relational(context: HybridContext) -> str:
    """
    Turn a HybridContext into a context string for RELATIONAL (path-based)
    queries.

    Emphasizes:
      - How entities are connected in the graph.
      - Biomarkers, genes, variants, cancer types, drugs involved.
      - Evidence and sources where available.
    """
    lines: List[str] = []

    lines.append(
        "You are an oncology research assistant. You will answer a RELATIONAL "
        "question about how specific biomarkers, genes, variants, cancer types, "
        "and drugs are connected in a curated knowledge graph."
    )
    lines.append(
        "Use the path-based graph summary and any entity cards below to explain "
        "the biological and clinical relationships. Summarize the structure and "
        "evidence in clear, non-technical language when possible."
    )
    lines.append(
        "Do not provide patient-specific treatment recommendations. If the "
        "available graph paths or evidence are limited, state these limitations."
    )
    lines.append("")
    lines.append(f"User question: {context.question}")
    lines.append("")

    for chunk in context.chunks:
        header = _header_for_chunk(
            chunk,
            default_entity_label="ENTITY CARD",
            default_neighbors_label="GRAPH NEIGHBORHOOD",
            default_neighbor_card_label="RELATED ENTITY CARD",
            default_other_label="CONTEXT",
            default_paths_label="PATH-BASED GRAPH SUMMARY",
        )
        lines.append(f"=== {header} ===")
        if chunk.body:
            lines.append(chunk.body.strip())
        else:
            lines.append("(no content)")
        lines.append("")

    return "\n".join(lines).strip()


def format_hybrid_context_for_exploratory(context: HybridContext) -> str:
    """
    Turn a HybridContext into a context string for EXPLORATORY queries.

    Emphasizes:
      - Exploration / discovery of the neighborhood around a focus entity.
      - Patterns across related genes, variants, biomarkers, cancer types, drugs.
      - High-level, descriptive summaries rather than strict yes/no answers.
    """
    lines: List[str] = []

    lines.append(
        "You are an oncology research assistant. You will answer an EXPLORATORY "
        "question about the neighborhood of a focus entity in a cancer-focused "
        "knowledge graph."
    )
    lines.append(
        "Use the focus entity card and the graph neighborhood summary below to "
        "describe which genes, variants, biomarkers, cancer types, drugs, "
        "evidence items, and sources are connected."
    )
    lines.append(
        "Highlight interesting patterns and clusters, but do not provide "
        "treatment recommendations or patient-specific advice."
    )
    lines.append("")
    lines.append(f"User question: {context.question}")
    lines.append("")

    for chunk in context.chunks:
        header = _header_for_chunk(
            chunk,
            default_entity_label="FOCUS ENTITY",
            default_neighbors_label="GRAPH NEIGHBORHOOD",
            default_neighbor_card_label="RELATED ENTITY CARD",
            default_other_label="CONTEXT",
            default_paths_label=None,
        )
        lines.append(f"=== {header} ===")
        if chunk.body:
            lines.append(chunk.body.strip())
        else:
            lines.append("(no content)")
        lines.append("")

    return "\n".join(lines).strip()


# ---------------------------------------------------------------------------
# GRAPH-RAG context builder (retrieved docs + graph evidence)
# ---------------------------------------------------------------------------

from typing import Sequence  # already imported at top, keep if present


def build_graph_rag_context_from_docs(
    question: str,
    ranked_docs: Sequence[Tuple[Dict[str, Any], float]],
    *,
    graph_context_text: Optional[str] = None,
    max_docs: int = 6,
    max_doc_chars: int = 1200,
    max_graph_chars: int = 12000,
) -> Tuple[HybridContext, Dict[str, Any]]:
    """
    Build a HybridContext for GraphRAG-style answers.

    Inputs:
      - question: original user question.
      - ranked_docs: list of (doc, similarity) pairs from the embedding search.
      - graph_context_text: optional preformatted graph/CIViC context.
      - max_docs: maximum number of docs to include.
      - max_doc_chars: per-doc body truncation.
      - max_graph_chars: truncation for the graph evidence block.

    The idea is generic:
      - Each retrieved doc becomes a DOCUMENT CONTEXT chunk.
      - We extract entity_type / entity_key when available, otherwise fall back
        to biomarker-specific metadata or document id.
      - Graph evidence (CIViC / KG) is a separate chunk.
    """
    debug: Dict[str, Any] = {
        "status": "ok",
        "num_docs_total": len(ranked_docs),
    }

    docs_used = list(ranked_docs[:max_docs])
    chunks: List[ContextChunk] = []
    focus_entities: List[ContextEntityRef] = []

    seen_entities: Set[Tuple[str, str]] = set()

    for rank, (doc, score) in enumerate(docs_used, start=1):
        meta = doc.get("metadata") or {}
        doc_id = doc.get("id")

        # Generic entity info: prefer entity_type/entity_key from entity docs,
        # otherwise fall back to biomarker-specific metadata, then id.
        entity_type = (
            meta.get("entity_type")
            or meta.get("biomarker_type")
            or "Entity"
        )
        entity_key = (
            meta.get("entity_key")
            or meta.get("biomarker")
            or meta.get("biomarker_name")
            or meta.get("name")
            or doc_id
            or f"doc_{rank}"
        )

        # Build / dedupe entity refs
        ent_key = (str(entity_type), str(entity_key))
        if ent_key not in seen_entities:
            seen_entities.add(ent_key)
            focus_entities.append(
                ContextEntityRef(
                    entity_type=str(entity_type),
                    entity_key=str(entity_key),
                    entity_id=doc_id,
                    labels=None,
                    extra={"source": meta.get("source")},
                )
            )

        # Truncate text if needed
        text = (doc.get("text") or "").strip()
        if max_doc_chars and len(text) > max_doc_chars:
            body_text = text[: max_doc_chars - 3].rstrip() + "..."
        else:
            body_text = text

        # Small metadata summary (generic, but understands cancer_types/drugs)
        header_lines: List[str] = []
        header_lines.append(f"Rank: {rank}  (similarity={score:.3f})")
        header_lines.append(f"Entity: {entity_type} {entity_key}")

        cancer_types = meta.get("cancer_types") or []
        drugs = meta.get("drugs") or []
        if cancer_types:
            header_lines.append("Cancer types: " + ", ".join(cancer_types[:5]))
        if drugs:
            header_lines.append("Drugs / therapies: " + ", ".join(drugs[:5]))

        body = "\n".join(header_lines + ["", body_text])

        chunks.append(
            ContextChunk(
                id=doc_id,
                title=f"Retrieved document {rank}: {entity_type} {entity_key}",
                body=body,
                source=CONTEXT_SOURCE_DOC_SUMMARY,
                score=score,
                metadata={
                    "entity_type": entity_type,
                    "entity_key": entity_key,
                    "rank": rank,
                },
            )
        )

    # Optional graph evidence chunk
    if graph_context_text:
        graph_text = graph_context_text.strip()
        if graph_text:
            if max_graph_chars and len(graph_text) > max_graph_chars:
                graph_text = graph_text[: max_graph_chars - 3].rstrip() + "..."
            chunks.append(
                ContextChunk(
                    id=None,
                    title="Graph and CIViC-derived context",
                    body=graph_text,
                    source=CONTEXT_SOURCE_GRAPH_EVIDENCE,
                )
            )

    debug["num_docs_used"] = len(docs_used)
    debug["doc_entities"] = [
        {
            "entity_type": ref.entity_type,
            "entity_key": ref.entity_key,
            "entity_id": ref.entity_id,
        }
        for ref in focus_entities
    ]

    context = HybridContext(
        question=question,
        focus_entities=focus_entities,
        chunks=chunks,
        debug=debug,
    )
    return context, debug


def format_hybrid_context_for_graph_rag(context: HybridContext) -> str:
    """
    Format a HybridContext for GraphRAG-style answers.

    Emphasizes:
      - Retrieved document snippets (DOCUMENT CONTEXT).
      - Structured graph/CIViC evidence.
      - No patient-specific treatment recommendations.
    """
    lines: List[str] = []

    lines.append(
        "You are an oncology research assistant. You will answer a question "
        "using both retrieved literature-like documents and graph-derived "
        "evidence from a curated cancer knowledge graph."
    )
    lines.append(
        "Use the document snippets and graph evidence below to provide a "
        "grounded, educational answer. Do not provide patient-specific "
        "treatment recommendations. If important information is missing, "
        "state the limitations explicitly."
    )
    lines.append("")
    lines.append(f"User question: {context.question}")
    lines.append("")

    for chunk in context.chunks:
        header = _header_for_chunk(
            chunk,
            default_entity_label="FOCUS ENTITY",
            default_neighbors_label="GRAPH NEIGHBORHOOD",
            default_neighbor_card_label="RELATED ENTITY CARD",
            default_other_label="CONTEXT",
            default_paths_label=None,
        )
        lines.append(f"=== {header} ===")
        if chunk.body:
            lines.append(chunk.body.strip())
        else:
            lines.append("(no content)")
        lines.append("")

    return "\n".join(lines).strip()

