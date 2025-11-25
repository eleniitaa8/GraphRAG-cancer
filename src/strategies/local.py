# src/strategies/local.py
from __future__ import annotations

import os
from typing import Optional, Tuple

from ..query_types import QueryIntent
from ..llm_metrics import LLMUsage
from ..entity_index import EntityDocIndex, load_entity_index
from ..context_builder import (
    HybridContext,
    build_local_entity_context,
    format_hybrid_context_for_local,
)
from ..rag import generate_answer_with_usage
from .biomarker_rag import answer_biomarker_rag


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Default model config for LOCAL LLM summarization.
# Falls back to GRAPH_RAG_* env vars if LOCAL_* are not provided.
DEFAULT_LOCAL_MODEL = (
    os.getenv("LOCAL_MODEL")
    or os.getenv("GRAPH_RAG_MODEL")
    or "gemini-2.5-flash"
)

DEFAULT_LOCAL_TEMPERATURE = float(os.getenv("LOCAL_TEMPERATURE", "0.0"))
DEFAULT_LOCAL_MAX_OUTPUT_TOKENS = int(os.getenv("LOCAL_MAX_OUTPUT_TOKENS", "4096"))

# Optional module-level cache for the default entity index.
_CACHED_ENTITY_INDEX: Optional[EntityDocIndex] = None


def _get_entity_index(entity_docs_path: Optional[str] = None) -> EntityDocIndex:
    """
    Load an EntityDocIndex, with simple caching for the default path.

    - If entity_docs_path is provided, always load from that path (no cache).
    - If not provided, lazy-load and cache the default index.
    """
    global _CACHED_ENTITY_INDEX

    if entity_docs_path:
        # Explicit path: do not cache globally to avoid confusion if tests
        # use multiple different paths.
        return load_entity_index(entity_docs_path)

    if _CACHED_ENTITY_INDEX is None:
        _CACHED_ENTITY_INDEX = load_entity_index()

    return _CACHED_ENTITY_INDEX


# ---------------------------------------------------------------------------
# PUBLIC API
# ---------------------------------------------------------------------------


def answer_local(
    intent: QueryIntent,
    top_k: int = 4,
    *,
    entity_docs_path: Optional[str] = None,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_output_tokens: Optional[int] = None,
) -> Tuple[str, Optional[LLMUsage]]:
    """
    Answer a LOCAL question using a hybrid context built from entity cards.

    Steps:
      1. Load (or reuse) the EntityDocIndex from entity_documents.jsonl.
      2. Use build_local_entity_context(...) to construct a HybridContext.
      3. If the context build fails (no focus entity / no card),
         fall back to biomarker GraphRAG.
      4. Format the hybrid context and call generate_answer_with_usage.

    Returns:
        (answer_text, usage) where usage is an LLMUsage object or None.
    """
    question = intent.get("raw_question") or ""
    if not question:
        # In practice raw_question should always be set by the orchestrator,
        # but we guard against missing values here.
        question = "Explain the focus oncology entity in this LOCAL question."

    # 1) Load entity index (or fall back to GraphRAG if unavailable).
    try:
        entity_index = _get_entity_index(entity_docs_path)
    except FileNotFoundError:
        fallback_answer, fallback_usage = answer_biomarker_rag(question, top_k)
        answer = (
            "[Routing note] Entity documents file not found for LOCAL hybrid "
            "context; falling back to biomarker GraphRAG.\n\n"
            + fallback_answer
        )
        return answer, fallback_usage
    except Exception as exc:
        fallback_answer, fallback_usage = answer_biomarker_rag(question, top_k)
        answer = (
            "[Routing note] Error loading entity index for LOCAL hybrid "
            f"context ({exc}). Falling back to biomarker GraphRAG.\n\n"
            + fallback_answer
        )
        return answer, fallback_usage

    # 2) Build local entity context.
    context, debug = build_local_entity_context(
        intent,
        entity_index=entity_index,
        max_neighbor_cards_per_type=3,
    )

    status = debug.get("status", "unknown")

    if status != "ok":
        # No focus entity or no doc found → clean fallback to GraphRAG.
        reason = debug.get("reason") or status
        fallback_answer, fallback_usage = answer_biomarker_rag(question, top_k)
        answer = (
            "[Routing note] Could not build a LOCAL entity-centric context "
            f"({reason}). Falling back to biomarker GraphRAG.\n\n"
            + fallback_answer
        )
        return answer, fallback_usage

    # 3) Format hybrid context for LOCAL queries.
    context_block = format_hybrid_context_for_local(context)

    # 4) Call LLM via the shared RAG helper.
    model_name = model or DEFAULT_LOCAL_MODEL
    temp = DEFAULT_LOCAL_TEMPERATURE if temperature is None else float(temperature)
    max_tokens = (
        DEFAULT_LOCAL_MAX_OUTPUT_TOKENS
        if max_output_tokens is None
        else int(max_output_tokens)
    )

    answer_text, _resp, usage = generate_answer_with_usage(
        question=question,
        context_block=context_block,
        model_name=model_name,
        temperature=temp,
        max_output_tokens=max_tokens,
    )

    return answer_text, usage
