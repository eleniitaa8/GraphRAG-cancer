# src/strategies/biomarker_rag.py
from __future__ import annotations

import os
from typing import Optional, Tuple

from ..rag_graph import run_graph_rag
from ..llm_metrics import LLMUsage, build_usage_from_response

# Default location for your biomarker embeddings
DEFAULT_EMBEDDINGS_PATH = "data/exports/biomarker_embeddings.jsonl"

# Optional env-based defaults for the GraphRAG LLM
DEFAULT_GRAPH_RAG_MODEL = os.getenv("GRAPH_RAG_MODEL", "gemini-2.5-flash")
DEFAULT_GRAPH_RAG_TEMPERATURE = float(os.getenv("GRAPH_RAG_TEMPERATURE", "0.0"))
DEFAULT_GRAPH_RAG_MAX_OUTPUT_TOKENS = int(
    os.getenv("GRAPH_RAG_MAX_OUTPUT_TOKENS", "10000")
)
DEFAULT_GRAPH_RAG_EMBEDDING_MODEL = os.getenv(
    "GRAPH_RAG_EMBEDDING_MODEL", "gemini-embedding-001"
)


def answer_biomarker_rag(
    question: str,
    top_k: int = 4,
    embeddings_path: Optional[str] = None,
    *,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_output_tokens: Optional[int] = None,
    embedding_model: Optional[str] = None,
) -> Tuple[str, Optional[LLMUsage]]:
    """
    Answer a biomarker-centric question using the GraphRAG pipeline.

    This now calls src.rag_graph.run_graph_rag(...) directly (no subprocess)
    and returns both:
      - answer_text: the model's final answer string
      - usage: an LLMUsage object with token and cost estimates (or None on error)
    """
    path = embeddings_path or DEFAULT_EMBEDDINGS_PATH

    if not os.path.exists(path):
        error_msg = (
            f"[GraphRAG error] Embeddings file not found at: {path}\n"
            "Run your export + embeddings pipeline first, e.g.:\n"
            "  python -m src.export\n"
            "  python -m src.embeddings\n"
        )
        return error_msg, None

    # Resolve configuration (allow overrides via parameters, otherwise env/defaults)
    model_name = model or DEFAULT_GRAPH_RAG_MODEL
    temp = DEFAULT_GRAPH_RAG_TEMPERATURE if temperature is None else float(temperature)
    max_tokens = (
        DEFAULT_GRAPH_RAG_MAX_OUTPUT_TOKENS
        if max_output_tokens is None
        else int(max_output_tokens)
    )
    embed_model_name = embedding_model or DEFAULT_GRAPH_RAG_EMBEDDING_MODEL

    try:
        answer_text, response, _context_block = run_graph_rag(
            question=question,
            embeddings_path=path,
            top_k=top_k,
            temperature=temp,
            model=model_name,
            embedding_model=embed_model_name,
            max_output_tokens=max_tokens,
        )
    except Exception as exc:
        # Keep behaviour similar to the old subprocess wrapper: return an error string.
        error_msg = (
            "[GraphRAG backend error] Exception while running GraphRAG.\n"
            f"Question: {question!r}\n"
            f"Exception: {exc}"
        )
        return error_msg, None

    usage: Optional[LLMUsage] = None
    if response is not None:
        try:
            usage = build_usage_from_response(response, model=model_name)
        except Exception as exc:
            # If usage extraction fails, we don't want to kill the answer.
            # You can optionally log this somewhere else.
            # For now, just leave usage as None.
            _ = exc  # silence 'unused variable' if you don't log it
            usage = None

    return answer_text, usage
