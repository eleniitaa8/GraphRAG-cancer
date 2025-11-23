# src/rag_graph.py
from __future__ import annotations

import argparse
import json
import os
import re
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

from .graph_context import (
    build_graph_context_for_biomarkers,
    format_graph_context,
)

# Load .env so GEMINI_API_KEY is available for google-genai (for embeddings)
load_dotenv()


# ---------- Embedding + search utilities ---------- #

def _load_embeddings(path: str) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """
    Load document embeddings from a JSONL file.
    Each line is expected to contain: {id, text, metadata, embedding}.
    Returns (docs, embedding_matrix).
    """
    docs: List[Dict[str, Any]] = []
    vectors: List[List[float]] = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "embedding" not in obj:
                raise ValueError("Missing 'embedding' field in JSONL line.")
            emb = obj["embedding"]
            docs.append(obj)
            vectors.append(emb)

    if not vectors:
        raise ValueError(f"No embeddings found in file: {path}")

    matrix = np.array(vectors, dtype=np.float32)
    return docs, matrix


def _get_gemini_client() -> genai.Client:
    """
    Create a google-genai Client for embeddings.
    GEMINI_API_KEY / Vertex env vars are picked up from environment.
    """
    return genai.Client()


def _embed_query(
    client: genai.Client,
    query: str,
    model: str = "gemini-embedding-001",
) -> np.ndarray:
    """
    Embed the query text using the Gemini embedding model.
    Returns a 1D numpy array.
    """
    result = client.models.embed_content(
        model=model,
        contents=query,
    )

    vec = None
    if hasattr(result, "embedding") and result.embedding is not None:
        emb = result.embedding
        if hasattr(emb, "values"):
            vec = emb.values
    elif hasattr(result, "embeddings") and result.embeddings:
        emb0 = result.embeddings[0]
        if hasattr(emb0, "values"):
            vec = emb0.values

    if vec is None:
        raise RuntimeError(
            "Could not extract embedding vector from embed_content result."
        )

    return np.array(vec, dtype=np.float32)


def _cosine_similarities(
    doc_matrix: np.ndarray,
    query_vec: np.ndarray,
) -> np.ndarray:
    """
    Compute cosine similarity between each doc embedding and the query.
    Returns an array of shape (num_docs,).
    """
    q = query_vec.reshape(-1)
    if doc_matrix.shape[1] != q.shape[0]:
        raise ValueError(
            f"Dimension mismatch between docs ({doc_matrix.shape[1]}) "
            f"and query ({q.shape[0]})."
        )

    doc_norms = np.linalg.norm(doc_matrix, axis=1)
    q_norm = np.linalg.norm(q)
    denom = (doc_norms * q_norm) + 1e-8
    sims = np.dot(doc_matrix, q) / denom
    return sims


def _search_top_k(
    client: genai.Client,
    docs: List[Dict[str, Any]],
    doc_matrix: np.ndarray,
    query: str,
    top_k: int,
    embedding_model: str = "gemini-embedding-001",
) -> List[Tuple[Dict[str, Any], float]]:
    """
    Embed the query and return top_k (doc, similarity) pairs.
    """
    query_vec = _embed_query(client, query, model=embedding_model)
    sims = _cosine_similarities(doc_matrix, query_vec)

    top_k = min(top_k, len(docs))
    idxs = np.argsort(-sims)[:top_k]

    results: List[Tuple[Dict[str, Any], float]] = []
    for idx in idxs:
        results.append((docs[int(idx)], float(sims[int(idx)])))
    return results


def _extract_text_from_response(response: Any) -> Optional[str]:
    """
    Try to extract a textual answer from a google-genai GenerateContentResponse.

    Strategy:
    1) Use response.text if present.
    2) Fall back to candidates[].content.parts[].text.
    3) As a last resort, try response.to_dict() and search for 'text'-like fields.
    """
    # 1) Direct response.text
    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        return text

    # 2) Look into candidates[].content.parts[].text
    fragments: list[str] = []
    candidates = getattr(response, "candidates", None)
    if candidates:
        for cand in candidates:
            content = getattr(cand, "content", None)
            if content is None:
                continue
            parts = getattr(content, "parts", None) or []
            for part in parts:
                part_text = getattr(part, "text", None)
                if isinstance(part_text, str) and part_text.strip():
                    fragments.append(part_text)

    if fragments:
        return "\n".join(fragments)

    # 3) Last-resort: use to_dict() and search for any 'text' key
    if hasattr(response, "to_dict"):
        try:
            data = response.to_dict()
        except Exception:
            data = None
        if data:
            from collections.abc import Mapping

            def _find_text(obj) -> Optional[str]:
                if isinstance(obj, Mapping):
                    # Prefer 'text' key
                    t = obj.get("text")
                    if isinstance(t, str) and t.strip():
                        return t
                    # Recurse into values
                    for v in obj.values():
                        r = _find_text(v)
                        if r:
                            return r
                elif isinstance(obj, list):
                    for v in obj:
                        r = _find_text(v)
                        if r:
                            return r
                return None

            t = _find_text(data)
            if isinstance(t, str) and t.strip():
                return t

    return None

# ---------- Small text parsers ---------- #

def _shorten(text: str, max_len: int = 400) -> str:
    if not text:
        return ""
    text = text.strip()
    if len(text) <= max_len:
        return text
    return text[: max_len - 3].rstrip() + "..."


def _parse_biomarker_from_text(text: Optional[str]) -> Optional[str]:
    """
    Fallback: extract biomarker name from the document text header, e.g.
    'Biomarker: EGFR L858R'
    """
    if not text:
        return None
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.lower().startswith("biomarker:"):
            return line.split(":", 1)[1].strip() or None
    return None


def _parse_biomarker_type_from_text(text: Optional[str]) -> Optional[str]:
    """
    Fallback: extract biomarker type from the document text header, e.g.
    'Type: molecular_profile'
    """
    if not text:
        return None
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.lower().startswith("type:"):
            return line.split(":", 1)[1].strip() or None
    return None


# ---------- Context sanitization ---------- #

def _strip_sources_sections(text: str) -> str:
    """
    Remove 'Sources:' blocks (with PUBMED titles, FDA approval summaries, etc.)
    from the graph context.

    These citation titles are useful for humans, but tend to trigger stricter
    safety behaviour when combined with clinical questions.
    """
    if not text:
        return text

    # Match:
    #   Sources:
    #     - PUBMED ...
    #     - ...
    # up to the next blank line.
    pattern = r"(?m)^(\s*Sources:\n(?:\s*-\s.*\n)+)"
    return re.sub(pattern, "", text)


# ---------- Context formatting for documents ---------- #

def _format_docs_context(
    ranked_docs: List[Tuple[Dict[str, Any], float]]
) -> str:
    """
    Format a list of (doc, similarity) pairs into a readable text section.
    Assumes each doc has: id, text, metadata (with biomarker, etc.).
    """
    lines: List[str] = []
    lines.append("DOCUMENT CONTEXT")
    lines.append("================")
    lines.append("")

    for rank, (doc, sim) in enumerate(ranked_docs, start=1):
        doc_id = doc.get("id") or f"doc_{rank}"
        text = doc.get("text") or ""

        # Strip the "Key sources (publications)" section from the doc text,
        # mirroring src.rag.build_context_block.
        marker = "Key sources (publications):"
        if marker in text:
            text = text.split(marker, 1)[0].rstrip()

        meta = doc.get("metadata") or {}

        # Try metadata first, then parse from text
        biomarker = (
            meta.get("biomarker")
            or meta.get("biomarker_name")
            or _parse_biomarker_from_text(text)
            or "unknown"
        )
        btype = (
            meta.get("type")
            or meta.get("biomarker_type")
            or _parse_biomarker_type_from_text(text)
            or "unknown_type"
        )

        cancer_types = meta.get("cancer_types") or []
        drugs = meta.get("drugs") or []
        num_evidence = meta.get("num_evidence") or meta.get("num_evidence_items")

        lines.append(
            f"[DOC {rank}] id={doc_id}  (similarity={sim:.3f})  "
            f"biomarker={biomarker}  type={btype}"
        )

        if cancer_types:
            cancers_str = ", ".join(cancer_types)
            lines.append(f"  Cancer types: {cancers_str}")
        else:
            lines.append("  Cancer types: (none listed)")

        if drugs:
            drugs_str = ", ".join(drugs)
            lines.append(f"  Drugs / therapies: {drugs_str}")
        else:
            lines.append("  Drugs / therapies: (none listed)")

        if num_evidence is not None:
            lines.append(f"  Evidence items (count from doc metadata): {num_evidence}")

        lines.append("  Text summary:")
        lines.append(f"    { _shorten(text, max_len=600) }")
        lines.append("")

    return "\n".join(lines)


def _extract_biomarker_names(
    ranked_docs: List[Tuple[Dict[str, Any], float]]
) -> List[str]:
    """
    Extract biomarker names from doc.metadata['biomarker'].
    If that is missing, fall back to parsing 'Biomarker: ...' from the text.
    Deduplicates while preserving order.
    """
    seen = set()
    result: List[str] = []

    for doc, _sim in ranked_docs:
        meta = doc.get("metadata") or {}
        text = doc.get("text") or ""

        name = (
            meta.get("biomarker")
            or meta.get("biomarker_name")
            or _parse_biomarker_from_text(text)
        )

        if name and name not in seen:
            seen.add(name)
            result.append(name)

    return result

def run_graph_rag(
    question: str,
    embeddings_path: str,
    top_k: int = 4,
    temperature: float = 0.0,
    model: str = "gemini-2.5-flash",
    embedding_model: str = "gemini-embedding-001",
    max_output_tokens: int = 10000,
) -> Tuple[str, Optional[Any], str]:
    """
    Core GraphRAG pipeline used by both the CLI and the orchestrator.

    Steps:
        1) Load biomarker embeddings.
        2) Semantic search to get top_k docs.
        3) Extract biomarker names and build graph context from Neo4j.
        4) Format document + graph context into a single block.
        5) Call Gemini with that context and the user question.

    Returns:
        answer_text: final answer string (may contain a warning if no docs).
        response: raw Gemini GenerateContentResponse (or None if no LLM call).
        context_block: combined documents + graph context text.
    """
    # 1) Load embeddings and docs
    docs, matrix = _load_embeddings(embeddings_path)

    # 2) Create a Gemini client for embeddings and run semantic search
    embed_client = _get_gemini_client()
    try:
        ranked_docs = _search_top_k(
            client=embed_client,
            docs=docs,
            doc_matrix=matrix,
            query=question,
            top_k=top_k,
            embedding_model=embedding_model,
        )
    finally:
        embed_client.close()

    if not ranked_docs:
        # Mirror previous CLI behaviour: no LLM call, just a message.
        msg = "No documents retrieved from embeddings search."
        return msg, None, ""

    # 3) Extract biomarker names from metadata or text
    biomarker_names = _extract_biomarker_names(ranked_docs)
    if not biomarker_names:
        # We can still proceed with only DOCUMENT CONTEXT if we want.
        graph_context_list: List[Dict[str, Any]] = []
    else:
        # 4) Fetch graph context from Neo4j
        graph_context_list = build_graph_context_for_biomarkers(biomarker_names)

    # 5) Format contexts to text
    docs_context_text = _format_docs_context(ranked_docs)
    graph_context_text = format_graph_context(graph_context_list)

    # Optional: sanitize graph context (you had this commented out)
    # graph_context_text = _strip_sources_sections(graph_context_text)

    # Safety truncation to avoid very long prompts
    MAX_SECTION_CHARS = 12000
    if len(docs_context_text) > MAX_SECTION_CHARS:
        docs_context_text = docs_context_text[:MAX_SECTION_CHARS] + "\n...[truncated]"
    if len(graph_context_text) > MAX_SECTION_CHARS:
        graph_context_text = graph_context_text[:MAX_SECTION_CHARS] + "\n...[truncated]"

    context_block = docs_context_text + "\n\n" + graph_context_text

    # 6) Call Gemini text model directly
    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is not set in the environment/.env")

    llm_client = genai.Client()
    try:
        # Prompt: very close in spirit to your RAG one, but tailored to GraphRAG
        prompt = f"""
You are an oncology research assistant.

You have access to biomarker-centric documents (from CIViC) and a Neo4j graph
with genes, variants, cancer types, drugs, and evidence items.

Use ONLY the information in the context below to answer the user's question.
If the context is not sufficient, say that explicitly.

Do NOT give patient-specific treatment recommendations.
Frame everything as a summary of evidence for research and educational purposes only.

Context:
{context_block}

User question:
{question}
"""

        config = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            candidate_count=1,
        )

        response = llm_client.models.generate_content(
            model=model,
            contents=prompt,
            config=config,
        )

        answer_text = _extract_text_from_response(response) or ""
        answer_text = answer_text.strip()

        if not answer_text:
            answer_text = (
                "[GraphRAG] Model returned no textual output for this question. "
                "This may indicate a safety or content-filtering issue."
            )

        return answer_text, response, context_block

    finally:
        llm_client.close()

# ---------- CLI wiring ---------- #

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "GraphRAG v1: combine semantic search over biomarker docs "
            "with graph context from Neo4j, then call Gemini."
        )
    )
    parser.add_argument(
        "--embeddings",
        required=True,
        type=str,
        help="Path to biomarker embeddings JSONL file.",
    )
    parser.add_argument(
        "--question",
        required=True,
        type=str,
        help="Natural language question.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Number of top biomarker documents to retrieve.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature for Gemini text model.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gemini-2.5-flash",
        help="Gemini text model ID (e.g. gemini-2.5-flash).",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default="gemini-embedding-001",
        help=(
            "Embedding model to use for the query (should match the one used "
            "to build the embeddings file)."
        ),
    )
    parser.add_argument(
        "--show-context",
        action="store_true",
        help="Print the combined context (documents + graph) before the answer.",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=10000,
        help="Maximum number of tokens in the Gemini answer.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    answer_text, response, context_block = run_graph_rag(
        question=args.question,
        embeddings_path=args.embeddings,
        top_k=args.top_k,
        temperature=args.temperature,
        model=args.model,
        embedding_model=args.embedding_model,
        max_output_tokens=args.max_output_tokens,
    )

    if args.show_context and context_block:
        print("====== COMBINED CONTEXT (DOCUMENTS + GRAPH) ======")
        print(context_block)
        print("==================================================")
        print("")

    print("====== ANSWER (GraphRAG v1) ======")
    print((answer_text or "").strip())
    print("")
    print(
        "NOTE: This answer is for research/educational purposes only and "
        "is not medical advice."
    )


if __name__ == "__main__":
    main()
