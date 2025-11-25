import argparse
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List

from dotenv import load_dotenv
from google import genai


@dataclass
class Document:
    id: str
    text: str
    metadata: Dict[str, Any]


def load_documents(input_path: str) -> List[Document]:
    """
    Load RAG documents from a JSONL file.

    Each line should be a JSON object. We expect at least a 'text' field.
    We try to infer a stable document id from common keys ('id', 'biomarker_id', etc.).
    Everything that is not part of the text is kept as metadata.
    """
    documents: List[Document] = []

    with open(input_path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"Invalid JSON on line {lineno} of {input_path}: {e}"
                ) from e

            # Try to guess a reasonable id
            raw_id = (
                obj.get("id")
                or obj.get("biomarker_id")
                or obj.get("civic_id")
                or obj.get("name")
                or lineno
            )
            doc_id = str(raw_id)

            # Try to locate the main text field
            text = (
                obj.get("text")
                or obj.get("content")
                or obj.get("document")
                or obj.get("description")
            )
            if not text:
                raise ValueError(
                    f"Missing 'text' (or equivalent) field for document {doc_id} "
                    f"on line {lineno}"
                )

            # Everything else goes into metadata
            metadata = {
                k: v
                for k, v in obj.items()
                if k
                not in (
                    "text",
                    "content",
                    "document",
                    "description",
                )
            }

            documents.append(Document(id=doc_id, text=text, metadata=metadata))

    return documents


def embed_documents(
    documents: List[Document],
    model_name: str = "gemini-embedding-001",
) -> List[Dict[str, Any]]:
    """
    Call Gemini embeddings for each document and return a list of dicts ready
    to be written as JSONL.
    """
    load_dotenv()

    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is not set in the environment/.env")

    client = genai.Client()
    total = len(documents)
    results: List[Dict[str, Any]] = []

    for idx, doc in enumerate(documents, start=1):
        print(f"[{idx}/{total}] Embedding document: {doc.id}")

        try:
            response = client.models.embed_content(
                model=model_name,
                contents=doc.text,
            )
        except Exception as e:
            raise RuntimeError(f"Error embedding document {doc.id}: {e}") from e

        if not response.embeddings:
            raise RuntimeError(
                f"No embeddings returned for document {doc.id}"
            )

        embedding_values = response.embeddings[0].values

        results.append(
            {
                "id": doc.id,
                "text": doc.text,
                "metadata": doc.metadata,
                "embedding": embedding_values,
            }
        )

    return results


def write_embeddings(embeddings: List[Dict[str, Any]], output_path: str) -> None:
    """
    Write embeddings as JSONL. One JSON object per line with:
    { "id", "text", "metadata", "embedding": [..floats..] }
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for item in embeddings:
            f.write(json.dumps(item, ensure_ascii=False))
            f.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Embed RAG documents (e.g. biomarkers or generic entity cards) using Gemini and write them to JSONL."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        help=(
            "Path to input JSONL with documents "
            "(e.g. data/exports/biomarker_documents.jsonl or data/exports/entity_documents.jsonl)"
        ),
    )
    parser.add_argument(
        "--output",
        required=True,
        help=(
            "Path to output JSONL with embeddings "
            "(e.g. data/exports/biomarker_embeddings.jsonl or data/exports/entity_embeddings.jsonl)"
        ),
    )
    parser.add_argument(
        "--model",
        default="gemini-embedding-001",
        help="Gemini embedding model name (default: gemini-embedding-001)",
    )

    args = parser.parse_args()

    print(f"Loading documents from {args.input} ...")
    documents = load_documents(args.input)
    print(f"Loaded {len(documents)} documents")

    print(f"Embedding documents with model '{args.model}' ...")
    embedded_docs = embed_documents(documents, model_name=args.model)

    print(f"Writing embeddings to {args.output} ...")
    write_embeddings(embedded_docs, args.output)
    print("Done.")


if __name__ == "__main__":
    main()
