# src/strategies/biomarker_rag.py
from __future__ import annotations

import os
import subprocess
import sys
from typing import Optional


# Default location for your biomarker embeddings
DEFAULT_EMBEDDINGS_PATH = "data/exports/biomarker_embeddings.jsonl"


def answer_biomarker_rag(
    question: str,
    top_k: int = 4,
    embeddings_path: Optional[str] = None,
) -> str:
    """
    Use the existing GraphRAG pipeline (src.rag_graph CLI) to answer a question.

    This is a thin wrapper that:
      - Calls `python -m src.rag_graph --embeddings ... --question ... --top-k ...`
      - Returns the stdout from that process.

    Later, we can refactor src.rag_graph to expose a pure function and import it
    directly instead of using subprocess.
    """
    path = embeddings_path or DEFAULT_EMBEDDINGS_PATH

    if not os.path.exists(path):
        return (
            f"[GraphRAG error] Embeddings file not found at: {path}\n"
            "Run your export + embeddings pipeline first, e.g.:\n"
            "  python -m src.export\n"
            "  python -m src.embeddings\n"
        )

    cmd = [
        sys.executable,
        "-m",
        "src.rag_graph",
        "--embeddings",
        path,
        "--question",
        question,
        "--top-k",
        str(top_k),
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,  # we handle non-zero return codes manually
        )
    except Exception as exc:
        return (
            "[GraphRAG backend error] Failed to invoke src.rag_graph.\n"
            f"Command: {' '.join(cmd)}\n"
            f"Exception: {exc}"
        )

    if result.returncode != 0:
        return (
            "[GraphRAG backend error]\n"
            f"Command: {' '.join(cmd)}\n\n"
            f"STDERR:\n{(result.stderr or '').strip() or '(none)'}"
        )

    # For now we just return stdout as-is. If src.rag_graph prints both context
    # and answer, the caller will see all of it.
    return (result.stdout or "").strip()
