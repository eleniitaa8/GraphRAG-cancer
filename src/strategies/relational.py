# src/strategies/relational.py
from __future__ import annotations

import os

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from ..query_types import QueryIntent
from ..db import get_driver
from ..graph_context import build_graph_context_for_biomarkers, format_graph_context
from ..rag import generate_answer_with_usage
from ..llm_metrics import LLMUsage
from ..context_builder import (
    build_relational_context_from_paths,
    format_hybrid_context_for_relational,
)


KIND_TO_LABEL = {
    "biomarker": "Biomarker",
    "gene": "Gene",
    "variant": "Variant",
    "cancer_type": "CancerType",
    "drug": "Drug",
}

# Default model config for relational LLM summarization
DEFAULT_RELATIONAL_MODEL = (
    os.getenv("RELATIONAL_MODEL")
    or os.getenv("GRAPH_RAG_MODEL")
    or "gemini-2.5-flash"
)

DEFAULT_RELATIONAL_TEMPERATURE = float(
    os.getenv("RELATIONAL_TEMPERATURE")
    or os.getenv("GRAPH_RAG_TEMPERATURE")
    or "0.1"
)

DEFAULT_RELATIONAL_MAX_OUTPUT_TOKENS = int(
    os.getenv("RELATIONAL_MAX_OUTPUT_TOKENS")
    or os.getenv("GRAPH_RAG_MAX_OUTPUT_TOKENS")
    or "4096"
)


def _get_relational_model_config(
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_output_tokens: Optional[int] = None,
) -> Tuple[str, float, int]:
    """
    Resolve model, temperature and max_output_tokens for the relational backend.

    CLI/env overrides are not wired yet, but env vars allow configuration:
      - RELATIONAL_MODEL (fallback to GRAPH_RAG_MODEL)
      - RELATIONAL_TEMPERATURE (fallback to GRAPH_RAG_TEMPERATURE)
      - RELATIONAL_MAX_OUTPUT_TOKENS (fallback to GRAPH_RAG_MAX_OUTPUT_TOKENS)
    """
    model_name = model or DEFAULT_RELATIONAL_MODEL
    temp = temperature if temperature is not None else DEFAULT_RELATIONAL_TEMPERATURE
    max_toks = (
        max_output_tokens
        if max_output_tokens is not None
        else DEFAULT_RELATIONAL_MAX_OUTPUT_TOKENS
    )
    return model_name, temp, max_toks


# --------- Data structures for RELATIONAL backend --------- #


@dataclass
class TypedEntity:
    """
    A small wrapper around an entity extracted from the intent classifier.

    kind: logical type from QueryIntent.entities, e.g. "biomarker", "gene", "drug".
    name: the surface form detected in the question, e.g. "EGFR L858R".
    """
    kind: str
    name: str


@dataclass
class RelationalRoles:
    """
    Captures which entities are treated as "origins" vs "targets" for a RELATIONAL query.

    origins: upstream biology (typically biomarkers / genes / variants).
    targets: downstream clinical consequences (typically drugs / cancer types).
    """
    origins: List[TypedEntity]
    targets: List[TypedEntity]


class RelationalSearchStrategy(str, Enum):
    """
    Supported path search strategies for the RELATIONAL backend.

    - shortest_path:  Use Cypher shortestPath between origin and target sets.
    - k_hop_paths:    Enumerate paths up to k hops (with LIMIT) between origin/target.
    - neighborhood:   k-hop neighborhoods from origins (targets optional).
                      Useful when no explicit targets are given.
    """
    SHORTEST_PATH = "shortest_path"
    K_HOP_PATHS = "k_hop_paths"
    NEIGHBORHOOD = "neighborhood"

    @classmethod
    def from_string(cls, value: Optional[str]) -> "RelationalSearchStrategy":
        """
        Normalize a user-provided string into one of the supported strategies.
        Defaults to SHORTEST_PATH if unknown / None.
        """
        if not value:
            return cls.SHORTEST_PATH

        normalized = value.strip().lower()
        for member in cls:
            if member.value == normalized:
                return member

        # Fallback: shortest path is the safest general default
        return cls.SHORTEST_PATH


# --------- Helper: map QueryIntent.entities -> origins/targets --------- #


def _normalize_entities_from_intent(intent: QueryIntent) -> Dict[str, List[str]]:
    """
    Safely extract entities from QueryIntent and normalize to Dict[str, List[str]].

    - Ensures empty / None values are filtered out.
    - Ensures each value is a list of non-empty strings.
    """
    raw_entities: Any = intent.get("entities") or {}
    entities: Dict[str, List[str]] = {}

    if not isinstance(raw_entities, dict):
        return entities

    for kind, values in raw_entities.items():
        if values is None:
            continue
        if isinstance(values, str):
            values = [values]
        try:
            cleaned = [v.strip() for v in values if isinstance(v, str) and v.strip()]
        except TypeError:
            # values was not iterable; ignore this key
            continue
        if cleaned:
            entities[kind] = cleaned

    return entities


def _infer_entities_from_question_with_graph(
    session,
    question: str,
    limit_per_kind: int = 5,
) -> Dict[str, List[str]]:
    """
    Lightweight fallback: if the classifier returned no entities, try to recover
    them by scanning the question string against graph node names/symbols.

    This keeps the RELATIONAL backend functional even when the LLM entity
    extraction is empty (as seen in some benchmark queries).
    """
    q = (question or "").strip()
    if not q:
        return {}

    inferred: Dict[str, List[str]] = {}
    # Order chosen to prioritize origins first.
    kind_label_pairs = [
        ("biomarker", "Biomarker"),
        ("gene", "Gene"),
        ("variant", "Variant"),
        ("drug", "Drug"),
        ("cancer_type", "CancerType"),
    ]

    for kind, label in kind_label_pairs:
        query = f"""
        MATCH (n:{label})
        WHERE (
          (n.name   IS NOT NULL AND toLower($question) CONTAINS toLower(n.name)) OR
          (n.symbol IS NOT NULL AND toLower($question) CONTAINS toLower(n.symbol))
        )
        RETURN DISTINCT coalesce(n.symbol, n.name) AS name
        LIMIT $limit
        """
        rows = session.run(query, question=q, limit=limit_per_kind).data()
        names = [
            (r.get("name") or "").strip()
            for r in rows
            if isinstance(r.get("name"), str) and (r.get("name") or "").strip()
        ]
        if names:
            inferred[kind] = names

    return inferred


def _merge_entity_maps(
    primary: Dict[str, List[str]],
    secondary: Dict[str, List[str]],
) -> Dict[str, List[str]]:
    """
    Merge two entity dicts (kind -> list of strings) with de-duplication.
    """
    merged: Dict[str, List[str]] = {k: list(v) for k, v in primary.items()}

    for kind, values in secondary.items():
        if not isinstance(values, list):
            continue
        target_list = merged.setdefault(kind, [])
        for val in values:
            if not isinstance(val, str):
                continue
            clean = val.strip()
            if not clean:
                continue
            if clean not in target_list:
                target_list.append(clean)

    # Drop any now-empty entries
    return {k: v for k, v in merged.items() if v}

def _collect_biomarker_names_from_roles_and_paths(
    roles,
    paths: Iterable[Any],
) -> List[str]:
    """
    Collect biomarker names from:
      - the inferred relational roles (origins/targets), and
      - actual nodes in the path results.

    This lets us call build_graph_context_for_biomarkers(...) to pull detailed
    CIViC evidence for all relevant biomarkers in the subgraph.
    """
    names: Set[str] = set()

    # 1) From roles (intent)
    for ent in roles.origins + roles.targets:
        if getattr(ent, "kind", None) == "biomarker":
            nm = getattr(ent, "name", "").strip()
            if nm:
                names.add(nm)

    # 2) From the actual path nodes
    for p in paths:
        for node in p.nodes:
            labels = set(node.labels)
            if "Biomarker" in labels:
                props = dict(node)
                nm = props.get("name") or props.get("symbol")
                if isinstance(nm, str) and nm.strip():
                    names.add(nm.strip())

    return sorted(names)

def determine_relational_roles(intent: QueryIntent) -> RelationalRoles:
    """
    Decide which entities from the intent act as origins vs targets.

    Heuristics (v1):

    - Origins: prefer ["biomarker", "gene", "variant"] in that order.
    - Targets: from remaining entity kinds, prefer ["drug", "cancer_type"].
    - Fallbacks:
        - If no biomarker/gene/variant: first non-empty kind becomes origin.
        - If no drug/cancer_type among the remaining: the remaining non-empty kinds become targets.
        - If there are no targets at all, targets list is empty (answer_relational can then
          either explore all reachable drugs/cancers or fall back to GraphRAG).
    """
    entities = _normalize_entities_from_intent(intent)

    # Priority lists for origin / target selection
    origin_priority = ["biomarker", "gene", "variant"]
    target_priority = ["drug", "cancer_type"]

    # ---- Select origin kinds ---- #
    origin_kinds: List[str] = []

    for k in origin_priority:
        if entities.get(k):
            origin_kinds = [k]
            break

    if not origin_kinds:
        # Fallback: first non-empty kind
        for k, vals in entities.items():
            if vals:
                origin_kinds = [k]
                break

    # Build origins list
    origins: List[TypedEntity] = []
    for kind in origin_kinds:
        for name in entities.get(kind, []):
            origins.append(TypedEntity(kind=kind, name=name))

    # ---- Select target kinds ---- #
    remaining_keys = [k for k in entities.keys() if k not in origin_kinds]

    # First, prefer explicit drug / cancer_type among remaining kinds
    target_kinds: List[str] = [
        k for k in target_priority
        if k in remaining_keys and entities.get(k)
    ]

    # Fallback: if we still have no targets but do have other non-empty kinds
    if not target_kinds:
        for k in remaining_keys:
            if entities.get(k):
                target_kinds.append(k)

    # Build targets list
    targets: List[TypedEntity] = []
    for kind in target_kinds:
        for name in entities.get(kind, []):
            targets.append(TypedEntity(kind=kind, name=name))

    return RelationalRoles(origins=origins, targets=targets)


# --------- Neo4j resolution + path search helpers --------- #


def _kind_to_labels(kind: str) -> List[str]:
    """
    Map a logical entity kind (from the classifier) to Neo4j labels.

    This is intentionally simple for now but can be extended as the ontology grows.
    """
    k = kind.lower()
    if k == "gene":
        return ["Gene"]
    if k == "biomarker":
        return ["Biomarker"]
    if k == "variant":
        return ["Variant"]
    if k == "drug":
        return ["Drug"]
    if k in ("cancer_type", "disease"):
        return ["CancerType"]
    # Fallback: unknown kinds don't map to any label
    return []


def _resolve_entities_to_node_ids(
    session,
    entities: List[TypedEntity],
    limit_per_entity: int = 5,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Resolve a list of TypedEntity objects to Neo4j node element IDs.

    Strategy:
      1) Try exact match on name/symbol (case-insensitive).
      2) If nothing is found, fall back to a CONTAINS match on name/symbol.
      3) Return the list of elementId strings and some debug info per resolved entity.
    """
    node_ids: List[str] = []
    resolved_info: List[Dict[str, Any]] = []
    unresolved: List[TypedEntity] = []

    for ent in entities:
        label = KIND_TO_LABEL.get(ent.kind)
        if not label:
            unresolved.append(ent)
            continue

        # ---- Exact equality match ----
        eq_query = f"""
        MATCH (n:{label})
        WHERE
          (n.name   IS NOT NULL AND toLower(n.name)   = toLower($name)) OR
          (n.symbol IS NOT NULL AND toLower(n.symbol) = toLower($name))
        RETURN DISTINCT elementId(n) AS node_id, labels(n) AS labels, properties(n) AS props
        LIMIT $limit
        """

        rows = session.run(eq_query, name=ent.name, limit=limit_per_entity).data()

        # ---- Fallback: CONTAINS match on name/symbol ----
        if not rows:
            contains_query = f"""
            MATCH (n:{label})
            WHERE
              (n.name   IS NOT NULL AND toLower(n.name)   CONTAINS toLower($name)) OR
              (n.symbol IS NOT NULL AND toLower(n.symbol) CONTAINS toLower($name))
            RETURN DISTINCT elementId(n) AS node_id, labels(n) AS labels, properties(n) AS props
            LIMIT $limit
            """
            rows = session.run(contains_query, name=ent.name, limit=limit_per_entity).data()

        if not rows:
            unresolved.append(ent)
            continue

        for r in rows:
            node_ids.append(r["node_id"])
            resolved_info.append(
                {
                    "entity": ent.name,
                    "kind": ent.kind,
                    "labels": r.get("labels", []),
                    "props": r.get("props", {}),
                }
            )

    # (optional) you can log unresolved entities if you want:
    # if unresolved:
    #     print("[relational] Could not resolve entities:", unresolved)

    return node_ids, resolved_info


def _find_paths_between_sets(
    session,
    origin_ids: Iterable[str],
    target_ids: Iterable[str],
    strategy: RelationalSearchStrategy,
    *,
    max_hops: int,
    max_paths: int,
) -> List[Any]:
    """
    Run one of several Cypher strategies to find paths between origin and target node sets.

    - shortest_path: use Cypher shortestPath between origin and target sets.
    - k_hop_paths:  enumerate simple paths up to max_hops between origin/target.
    - neighborhood: k-hop neighborhoods from origins, optionally filtered by target ids.

    Uses elementId() (string-based internal IDs) instead of the deprecated id().
    Returns a list of Path objects.
    """
    origin_ids = list(origin_ids)
    target_ids = list(target_ids)

    if not origin_ids:
        return []

    has_targets = bool(target_ids)

    if strategy == RelationalSearchStrategy.SHORTEST_PATH and has_targets:
        query = f"""
        MATCH (start) WHERE elementId(start) IN $origin_ids
        MATCH (end)   WHERE elementId(end)   IN $target_ids
        MATCH p = shortestPath((start)-[*1..{max_hops}]-(end))
        RETURN p
        LIMIT $max_paths
        """
        result = session.run(
            query,
            origin_ids=origin_ids,
            target_ids=target_ids,
            max_paths=max_paths,
        )
        return [record["p"] for record in result]

    # For SHORTEST_PATH without explicit targets, we degrade to K_HOP_PATHS-style behavior.
    if strategy in (RelationalSearchStrategy.K_HOP_PATHS, RelationalSearchStrategy.SHORTEST_PATH):
        if has_targets:
            query = f"""
            MATCH (start) WHERE elementId(start) IN $origin_ids
            MATCH (end)   WHERE elementId(end)   IN $target_ids
            MATCH p = (start)-[*1..{max_hops}]-(end)
            RETURN p
            LIMIT $max_paths
            """
            result = session.run(
                query,
                origin_ids=origin_ids,
                target_ids=target_ids,
                max_paths=max_paths,
            )
        else:
            # No explicit targets: explore paths to any reachable Drug / CancerType
            query = f"""
            MATCH (start) WHERE elementId(start) IN $origin_ids
            MATCH p = (start)-[*1..{max_hops}]-(end)
            WHERE (end:Drug OR end:CancerType)
            RETURN p
            LIMIT $max_paths
            """
            result = session.run(
                query,
                origin_ids=origin_ids,
                max_paths=max_paths,
            )

        return [record["p"] for record in result]

    # NEIGHBORHOOD: generic k-hop neighborhoods from origins.
    # If target_ids provided, we only keep paths that end at those nodes.
    if strategy == RelationalSearchStrategy.NEIGHBORHOOD:
        if has_targets:
            query = f"""
            MATCH (start) WHERE elementId(start) IN $origin_ids
            MATCH p = (start)-[*1..{max_hops}]-(end)
            WHERE elementId(end) IN $target_ids
            RETURN p
            LIMIT $max_paths
            """
            result = session.run(
                query,
                origin_ids=origin_ids,
                target_ids=target_ids,
                max_paths=max_paths,
            )
        else:
            query = f"""
            MATCH (start) WHERE elementId(start) IN $origin_ids
            MATCH p = (start)-[*1..{max_hops}]-(end)
            RETURN p
            LIMIT $max_paths
            """
            result = session.run(
                query,
                origin_ids=origin_ids,
                max_paths=max_paths,
            )

        return [record["p"] for record in result]

    # Fallback (should not be reached)
    return []


# --------- Summarization helpers --------- #


def _primary_label(labels: Iterable[str]) -> str:
    labs = list(labels)
    if not labs:
        return "Node"
    # Prefer known labels if present
    preferred = ["Biomarker", "Variant", "Gene", "CancerType", "Drug", "EvidenceItem", "Source"]
    for p in preferred:
        if p in labs:
            return p
    return sorted(labs)[0]


def _node_display_name(label: str, props: Dict[str, Any]) -> str:
    """
    Choose a human-readable name for a node, based on its label and properties.
    This is deliberately defensive: we try several candidate keys.
    """
    # Label-specific candidates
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

    # Generic fallbacks
    for key in ["name", "symbol", "id"]:
        val = props.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if val is not None and not isinstance(val, (dict, list)):
            return str(val)

    # Final fallback
    return f"{label}"


def _collect_node_summaries_from_paths(paths: List[Any]) -> Dict[str, Set[str]]:
    """
    Scan all paths and collect sets of display names per label, for summary sections.
    """
    by_label: Dict[str, Set[str]] = {}

    for path in paths:
        for node in path.nodes:
            labels = list(node.labels)
            primary = _primary_label(labels)
            props = dict(node)
            name = _node_display_name(primary, props)
            if primary not in by_label:
                by_label[primary] = set()
            by_label[primary].add(name)

    return by_label


def _format_example_paths(paths: List[Any], max_examples: int = 3) -> List[str]:
    """
    Turn a few paths into human-readable strings like:
      [Biomarker] EGFR L858R -> [EvidenceItem] CIVIC_123 -> [Drug] Osimertinib
    """
    lines: List[str] = []
    for i, path in enumerate(paths[:max_examples], start=1):
        segments: List[str] = []
        for node in path.nodes:
            label = _primary_label(list(node.labels))
            props = dict(node)
            name = _node_display_name(label, props)
            segments.append(f"[{label}] {name}")
        lines.append(f"{i}. " + " -> ".join(segments))
    return lines


def _summarize_paths(
    roles: RelationalRoles,
    paths: List[Any],
    strategy: RelationalSearchStrategy,
    max_hops: int,
) -> str:
    """
    Build a multi-section textual answer from the discovered paths.
    """
    if not paths:
        origin_desc = ", ".join(f"{e.kind}='{e.name}'" for e in roles.origins) or "None"
        target_desc = ", ".join(f"{e.kind}='{e.name}'" for e in roles.targets) or "None"
        return (
            "Relational backend: no explicit graph paths were found connecting the "
            f"origin entities ({origin_desc}) and target entities ({target_desc}) "
            f"within {max_hops} hops in the current knowledge graph.\n\n"
            "This does not mean there is no relationship in the broader literature; "
            "it only reflects what is currently stored in this Neo4j subset."
        )

    origin_desc = ", ".join(f"{e.kind}='{e.name}'" for e in roles.origins) or "None"
    target_desc = ", ".join(f"{e.kind}='{e.name}'" for e in roles.targets) or "None"

    by_label = _collect_node_summaries_from_paths(paths)

    lines: List[str] = []
    lines.append("Relational graph explanation (path-based backend)")
    lines.append("")
    lines.append(f"- Strategy used: {strategy.value}")
    lines.append(f"- Max hops:     {max_hops}")
    lines.append(f"- Paths found:  {len(paths)}")
    lines.append(f"- Origins:      {origin_desc}")
    lines.append(f"- Targets:      {target_desc or 'None (discovery mode)'}")
    lines.append("")

    # --- Section: key entities involved --- #
    def _section(title: str, label: str):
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

    # Evidence items and sources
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

    # Example paths
    example_paths = _format_example_paths(paths, max_examples=3)
    if example_paths:
        lines.append("**Example graph paths**")
        for line in example_paths:
            lines.append(f"- {line}")
        lines.append("")

    lines.append(
        "Note: this section describes the raw graph structure only; "
        "the final user-facing answer may include an additional LLM-generated summary."
    )

    return "\n".join(lines)


# --------- Public entrypoint (to be integrated with query_engine) --------- #


def run_relational_backend(
    intent: QueryIntent,
    *,
    strategy: str = "shortest_path",
    max_hops: int = 4,
    max_paths: int = 20,
    return_context: bool = False,
    include_context_block: bool = True,
) -> Tuple[str, int, Optional[LLMUsage], Optional[str]]:
    """
    Internal helper for the orchestrator.

    Pipeline:
      1. Infer relational roles (origins/targets) from the QueryIntent.
      2. Resolve those entities to Neo4j nodes.
      3. Run a path search according to the chosen strategy.
      4. Summarize the resulting subgraph into a text context (graph structure).
      5. Build a biomarker-centric evidence context from CIViC.
      6. Call the RAG LLM helper with (question, combined_context).

    Returns:
        answer_text: str  - LLM-generated answer, grounded in the graph + evidence context.
        num_paths:   int  - number of paths that were found (for fallback logic).
        usage:       Optional[LLMUsage] - LLM cost/usage for the final summarization.
        context:     Optional[str] - combined context fed to the LLM (when return_context=True).
    """
    strategy_enum = RelationalSearchStrategy.from_string(strategy)
    question = intent.get("raw_question") or "No raw_question provided in QueryIntent."

    driver = get_driver()
    with driver.session() as session:
        # 1) Start with classifier-provided entities, then patch them using the graph
        #    when origins/targets are missing. This handles benchmark cases where the
        #    classifier returned an empty entity map.
        roles = determine_relational_roles(intent)
        if not roles.origins or not roles.targets:
            inferred = _infer_entities_from_question_with_graph(session, question)
            if inferred:
                merged_entities = _merge_entity_maps(
                    _normalize_entities_from_intent(intent),
                    inferred,
                )
                patched_intent = dict(intent)
                patched_intent["entities"] = merged_entities
                roles = determine_relational_roles(patched_intent)

        if not roles.origins:
            text = (
                "Relational backend: no origin entities could be inferred from the question. "
                "Cannot run path-based reasoning. (A GraphRAG fallback may still be appropriate.)"
            )
            return text, 0, None, None

        origin_ids, _origin_info = _resolve_entities_to_node_ids(session, roles.origins)
        target_ids, _target_info = _resolve_entities_to_node_ids(session, roles.targets)

        paths = _find_paths_between_sets(
            session,
            origin_ids,
            target_ids,
            strategy_enum,
            max_hops=max_hops,
            max_paths=max_paths,
        )

    num_paths = len(paths)

    # If there are no paths, return the graph-only explanation and let the orchestrator
    # decide whether to fall back to GraphRAG.
    if num_paths == 0:
        no_paths_text = _summarize_paths(
            roles,
            paths,
            strategy_enum,
            max_hops,
        )
        return no_paths_text, 0, None, None

    # ---------- 1) Graph-structure context from paths via ContextBuilder ---------- #
    roles_info: Dict[str, Any] = {
        "origins": [{"kind": e.kind, "name": e.name} for e in roles.origins],
        "targets": [{"kind": e.kind, "name": e.name} for e in roles.targets],
        "strategy": strategy_enum.value,
        "max_hops": max_hops,
    }

    try:
        hybrid_context, ctx_debug = build_relational_context_from_paths(
            question=question,
            roles_info=roles_info,
            paths=paths,
            # Let ContextBuilder lazily load the default EntityDocIndex.
            entity_index=None,
        )
        path_context_block = format_hybrid_context_for_relational(hybrid_context)
    except Exception as e:
        # Be robust: if ContextBuilder or the entity index fails for any reason,
        # fall back to the legacy path summarization.
        # (This keeps the backend usable even if entity_documents.jsonl is missing.)
        path_context_block = _summarize_paths(
            roles,
            paths,
            strategy_enum,
            max_hops,
        )

    # ---------- 2) Biomarker-centric CIViC evidence context ---------- #
    biomarker_names = _collect_biomarker_names_from_roles_and_paths(roles, paths)

    evidence_context_block = ""
    if biomarker_names:
        try:
            graph_ctx = build_graph_context_for_biomarkers(biomarker_names)
            evidence_context_block = format_graph_context(graph_ctx)
        except Exception as e:
            # Be robust: if something goes wrong, we still have the path context.
            evidence_context_block = (
                f"[Warning] Failed to build biomarker-centric evidence context "
                f"for {biomarker_names}: {e}"
            )

    if evidence_context_block:
        combined_context_block = (
            path_context_block
            + "\n\n===== BIOMARKER-CENTRIC EVIDENCE FROM CIViC =====\n\n"
            + evidence_context_block
        )
    else:
        combined_context_block = path_context_block

    # ---------- 3) Final LLM answer using the combined context ---------- #
    model_name, model_temp, model_max_tokens = _get_relational_model_config()

    llm_answer, response, usage = generate_answer_with_usage(
        question=question,
        context_block=combined_context_block,
        model_name=model_name,
        temperature=model_temp,
        max_output_tokens=model_max_tokens,
    )

    final_answer = (
        llm_answer
        + (
            "\n\n---\n\n"
            "Graph + evidence context used for this answer (derived from Neo4j and CIViC):\n\n"
            + combined_context_block
            if include_context_block
            else ""
        )
    )

    if usage is None and response is not None:
        usage = None

    return final_answer, num_paths, usage, combined_context_block if return_context else None


def answer_relational(
    intent: QueryIntent,
    *,
    strategy: str = "shortest_path",
    max_hops: int = 4,
    max_paths: int = 20,
) -> str:
    """
    Public convenience wrapper used in small tests or future CLIs.

    The orchestrator should use run_relational_backend(...) to also get num_paths.
    """
    text, _, _, _ = run_relational_backend(
        intent,
        strategy=strategy,
        max_hops=max_hops,
        max_paths=max_paths,
    )
    return text
