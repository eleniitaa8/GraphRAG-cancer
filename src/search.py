import argparse
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
from dotenv import load_dotenv
from google import genai


@dataclass
class EmbeddedDocument:
    id: str
    text: str
    metadata: Dict[str, Any]
    embedding: np.ndarray


def load_embedded_documents(path: str) -> List[EmbeddedDocument]:
    """
    Load embedded documents from a JSONL file produced by src.embeddings.
    """
    documents: List[EmbeddedDocument] = []

    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"Invalid JSON on line {lineno} of {path}: {e}"
                ) from e

            emb_list = obj.get("embedding")
            if emb_list is None:
                raise ValueError(
                    f"Missing 'embedding' field on line {lineno} of {path}"
                )

            embedding = np.array(emb_list, dtype=float)

            documents.append(
                EmbeddedDocument(
                    id=str(obj.get("id")),
                    text=obj.get("text", ""),
                    metadata=obj.get("metadata", {}),
                    embedding=embedding,
                )
            )

    if not documents:
        raise ValueError(f"No documents loaded from {path}")

    return documents


def normalize_matrix(matrix: np.ndarray) -> np.ndarray:
    """
    L2-normalize each row vector in a matrix.
    """
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def build_embedding_matrix(
    documents: List[EmbeddedDocument],
) -> np.ndarray:
    """
    Stack document embeddings into a 2D NumPy array (n_docs x dim).
    """
    return np.vstack([doc.embedding for doc in documents])


def embed_query(
    query: str,
    model_name: str = "gemini-embedding-001",
) -> np.ndarray:
    """
    Use Gemini to embed a query string.
    """
    load_dotenv()

    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is not set in the environment/.env")

    client = genai.Client()

    try:
        response = client.models.embed_content(
            model=model_name,
            contents=query,
        )
    except Exception as e:
        raise RuntimeError(f"Error embedding query: {e}") from e

    if not response.embeddings:
        raise RuntimeError("No embeddings returned for query")

    return np.array(response.embeddings[0].values, dtype=float)


def semantic_search(
    documents: List[EmbeddedDocument],
    matrix: np.ndarray,
    query: str,
    model_name: str = "gemini-embedding-001",
    top_k: int = 5,
) -> List[Tuple[EmbeddedDocument, float]]:
    """
    Compute cosine similarity between query embedding and document embeddings.
    Returns a list of (document, similarity) sorted by similarity descending.
    """
    query_emb = embed_query(query, model_name=model_name)

    # Normalize both for cosine similarity
    matrix_norm = normalize_matrix(matrix)
    query_norm = query_emb / (np.linalg.norm(query_emb) or 1.0)

    # Similarity = dot(normalized_doc, normalized_query)
    similarities = matrix_norm @ query_norm

    top_k = max(1, min(top_k, len(documents)))
    indices = np.argsort(-similarities)[:top_k]

    results: List[Tuple[EmbeddedDocument, float]] = []
    for idx in indices:
        results.append((documents[idx], float(similarities[idx])))

    return results


def _merge_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
    """
    Your exporter wrapped metadata twice (metadata -> {id, metadata, ...}).
    This helper tries to flatten that a bit without making assumptions.
    """
    if not meta:
        return {}

    merged = dict(meta)
    inner = meta.get("metadata")
    if isinstance(inner, dict):
        # Inner keys override outer if duplicated
        merged = {**merged, **inner}
    return merged


def _format_optional_list(value: Any) -> str:
    if isinstance(value, list):
        return ", ".join(str(v) for v in value)
    if isinstance(value, str):
        return value
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Semantic search over biomarker embeddings using Gemini."
    )
    parser.add_argument(
        "--embeddings",
        required=True,
        help=(
            "Path to JSONL with embeddings "
            "(e.g. data/exports/biomarker_embeddings.jsonl)"
        ),
    )
    parser.add_argument(
        "--query",
        required=True,
        help="Natural language query string.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top results to return (default: 5).",
    )
    parser.add_argument(
        "--model",
        default="gemini-embedding-001",
        help="Gemini embedding model name (default: gemini-embedding-001).",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=400,
        help="Maximum number of characters of document text to print.",
    )

    args = parser.parse_args()

    print(f"Loading embeddings from {args.embeddings} ...")
    documents = load_embedded_documents(args.embeddings)
    print(f"Loaded {len(documents)} embedded documents")

    matrix = build_embedding_matrix(documents)

    print(f"Running semantic search for query: {args.query!r}")
    results = semantic_search(
        documents,
        matrix,
        query=args.query,
        model_name=args.model,
        top_k=args.top_k,
    )

    print()
    print(f"Top {len(results)} results:")
    print("-" * 80)
    for rank, (doc, score) in enumerate(results, start=1):
        snippet = doc.text.replace("\n", " ")
        if len(snippet) > args.max_chars:
            snippet = snippet[: args.max_chars].rstrip() + "..."

        merged_meta = _merge_metadata(doc.metadata)

        biomarker_civic_id = merged_meta.get("id") or merged_meta.get("civic_id")
        biomarker_name = merged_meta.get("name") or merged_meta.get("biomarker_name")
        biomarker_type = merged_meta.get("type") or merged_meta.get("biomarker_type")
        cancer_types = _format_optional_list(
            merged_meta.get("cancer_types")
            or merged_meta.get("cancer_type_names")
            or merged_meta.get("disease_names")
        )
        drugs = _format_optional_list(
            merged_meta.get("drugs")
            or merged_meta.get("drug_names")
            or merged_meta.get("therapy_names")
        )

        print(f"{rank}. id={doc.id}  similarity={score:.4f}")
        if biomarker_civic_id:
            print(f"   CIViC biomarker id: {biomarker_civic_id}")
        if biomarker_name:
            print(f"   Biomarker name: {biomarker_name}")
        if biomarker_type:
            print(f"   Type: {biomarker_type}")
        if cancer_types:
            print(f"   Cancer types: {cancer_types}")
        if drugs:
            print(f"   Related drugs: {drugs}")
        print(f"   text: {snippet}")

        if merged_meta:
            # Show a minimal list of keys for debugging
            print(
                f"   metadata keys: {', '.join(sorted(map(str, merged_meta.keys())))}"
            )
        print("-" * 80)


if __name__ == "__main__":
    main()
