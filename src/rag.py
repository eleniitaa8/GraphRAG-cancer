import argparse
import os
from typing import List, Tuple

from dotenv import load_dotenv
from google import genai
from google.genai import types

from .search import (  # reuse existing logic
    EmbeddedDocument,
    build_embedding_matrix,
    load_embedded_documents,
    semantic_search,
)


def build_context_block(
    results: List[Tuple[EmbeddedDocument, float]],
    max_chars_per_doc: int = 1200,
) -> str:
    """
    Turn top-k results into a text block to feed into Gemini.
    """
    blocks = []

    for idx, (doc, score) in enumerate(results, start=1):
        text = doc.text.strip()
        if len(text) > max_chars_per_doc:
            text = text[:max_chars_per_doc].rstrip() + "..."

        meta = doc.metadata or {}
        inner = meta.get("metadata", {})
        merged = {**meta, **inner} if isinstance(inner, dict) else meta

        biomarker_civic_id = merged.get("id") or merged.get("civic_id")
        biomarker_name = merged.get("name") or merged.get("biomarker_name")
        biomarker_type = merged.get("type") or merged.get("biomarker_type")

        cancer_types = merged.get("cancer_types") or merged.get(
            "cancer_type_names"
        )
        drugs = merged.get("drugs") or merged.get("drug_names")

        def _fmt_list(v):
            if isinstance(v, list):
                return ", ".join(str(x) for x in v)
            if isinstance(v, str):
                return v
            return ""

        block_lines = [
            f"[DOC {idx}] id={doc.id}  similarity={score:.3f}",
        ]
        if biomarker_civic_id:
            block_lines.append(f"  CIViC biomarker id: {biomarker_civic_id}")
        if biomarker_name:
            block_lines.append(f"  Biomarker name: {biomarker_name}")
        if biomarker_type:
            block_lines.append(f"  Type: {biomarker_type}")
        if cancer_types:
            block_lines.append(f"  Cancer types: {_fmt_list(cancer_types)}")
        if drugs:
            block_lines.append(f"  Related drugs: {_fmt_list(drugs)}")

        block_lines.append("  Text:")
        block_lines.append(f"  {text}")

        blocks.append("\n".join(block_lines))

    return "\n\n".join(blocks)


def generate_answer(
    question: str,
    context_block: str,
    model_name: str = "gemini-2.5-flash",
    temperature: float = 0.1,
    max_output_tokens: int = 1024,
    top_p: float = 0.9,
    top_k: int = 40,
    seed: int | None = None,
) -> str:
    """
    Call Gemini to generate an evidence-based answer using the retrieved context.

    Lower temperature/top_p -> more deterministic, less creative.
    """
    load_dotenv()

    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is not set in the environment/.env")

    client = genai.Client()

    prompt = f"""
You are an oncology research assistant.

You have access to evidence summaries from the CIViC database, formatted as biomarker-centric documents.
Use ONLY the information in the context below to answer the user's question.
If the context is not sufficient, say that explicitly.

Do NOT give patient-specific treatment recommendations.
Frame everything as a summary of evidence for research and educational purposes only.

Context:
{context_block}

User question:
{question}

Now provide a concise answer that:
- Mentions relevant biomarkers, cancer types and drugs explicitly.
- Summarizes the key evidence and, if possible, the trial designs mentioned.
- States clearly when data is limited or uncertain.
"""

    config = types.GenerateContentConfig(
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        max_output_tokens=max_output_tokens,
        candidate_count=1,
        seed=seed,
    )

    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=config,
    )

    return response.text


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Simple RAG: semantic search over biomarker embeddings + Gemini answer."
        )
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
        "--question",
        required=True,
        help="Natural language question.",
    )
    parser.add_argument(
        "--embed-model",
        default="gemini-embedding-001",
        help="Gemini embedding model name (default: gemini-embedding-001).",
    )
    parser.add_argument(
        "--llm-model",
        default="gemini-2.5-flash",
        help="Gemini text model to use for answering (default: gemini-2.5-flash).",
    )
    parser.add_argument(
        "--max-chars-per-doc",
        type=int,
        default=1200,
        help="Maximum characters per document to include in context.",
    )

    parser.add_argument(
    "--temperature",
    type=float,
    default=0.0,
    help="Sampling temperature (0.0-1.0, lower = less random).",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=1024,
        help="Maximum number of tokens in the model answer.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="Nucleus sampling parameter top_p (0.0-1.0).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=40,
        help="Top-k sampling parameter.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for the model (optional, for reproducibility).",
    )

    args = parser.parse_args()

    print(f"Loading embeddings from {args.embeddings} ...")
    docs = load_embedded_documents(args.embeddings)
    print(f"Loaded {len(docs)} embedded documents")

    matrix = build_embedding_matrix(docs)

    print(f"Retrieving top {args.top_k} documents for question: {args.question!r}")
    results = semantic_search(
        docs,
        matrix,
        query=args.question,
        model_name=args.embed_model,
        top_k=args.top_k,
    )

    context_block = build_context_block(results, max_chars_per_doc=args.max_chars_per_doc)

    print("\n===== CONTEXT SENT TO LLM =====")
    print(context_block)
    print("===== END CONTEXT =====\n")

    print(f"Calling Gemini model: {args.llm_model}")
    answer = generate_answer(
        question=args.question,
        context_block=context_block,
        model_name=args.llm_model,
        temperature=args.temperature,
        max_output_tokens=args.max_output_tokens,
        top_p=args.top_p,
        top_k=args.top_k,
        seed=args.seed,
    )

    print("\n===== MODEL ANSWER (RESEARCH / EDUCATIONAL ONLY) =====")
    print(answer.strip())
    print("===== END ANSWER =====")


if __name__ == "__main__":
    main()
