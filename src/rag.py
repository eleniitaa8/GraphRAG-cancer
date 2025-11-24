import argparse
import os
from typing import Any, List, Optional, Tuple

from dotenv import load_dotenv
from google import genai
from google.genai import types

from .search import (  # reuse existing logic
    EmbeddedDocument,
    build_embedding_matrix,
    load_embedded_documents,
    semantic_search,
)
from .llm_metrics import LLMUsage, build_usage_from_response

def _extract_text_from_response(response) -> str | None:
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

            def _find_text(obj) -> str | None:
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

        # 🔹 Strip the "Key sources (publications)" section from the doc text,
        # because titles like "FDA approval summary..." seem to trigger
        # stricter safety behaviour in some cases.
        marker = "Key sources (publications):"
        if marker in text:
            text = text.split(marker, 1)[0].rstrip()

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
    Gemini call for RAG with robust fallbacks.

    Stage 1: Normal RAG (context + question).
    Stage 2: Neutral context-only summarization.
    Stage 3: As a last resort, answer from model knowledge only
             (explicitly labeled as a fallback, not strictly RAG).
    """
    answer, _resp, _usage = generate_answer_with_usage(
        question=question,
        context_block=context_block,
        model_name=model_name,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        top_p=top_p,
        top_k=top_k,
        seed=seed,
    )
    return answer


def generate_answer_with_usage(
    question: str,
    context_block: str,
    model_name: str = "gemini-2.5-flash",
    temperature: float = 0.1,
    max_output_tokens: int = 1024,
    top_p: float = 0.9,
    top_k: int = 40,
    seed: Optional[int] = None,
) -> Tuple[str, Optional[Any], Optional[LLMUsage]]:
    """
    Enhanced variant of generate_answer that also returns:
      - the raw Gemini response used for the final answer (or None if no call succeeded),
      - an LLMUsage object built from that response (or None).
    """
    load_dotenv()

    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is not set in the environment/.env")

    client = genai.Client()

    # Clip context a bit just in case
    MAX_CTX_CHARS = 12000
    ctx = context_block.strip()
    if len(ctx) > MAX_CTX_CHARS:
        ctx = ctx[:MAX_CTX_CHARS].rstrip() + "\n...[context truncated]"

    config = types.GenerateContentConfig(
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        max_output_tokens=max_output_tokens,
        candidate_count=1,
        seed=seed,
    )

    # ---------- Stage 1: normal RAG prompt ---------- #
    prompt1 = f"""
You are an oncology research assistant.

You have access to evidence summaries from the CIViC database, formatted as biomarker-centric documents.
Use ONLY the information in the context below to answer the user's question.
If the context is not sufficient, say that explicitly.

Do NOT give patient-specific treatment recommendations.
Frame everything as a summary of evidence for research and educational purposes only.

Context:
{ctx}

User question:
{question}

Now provide a concise answer that:
- Mentions relevant biomarkers, cancer types and drugs explicitly.
- Summarizes the key evidence and, if possible, the trial designs mentioned.
- States clearly when data is limited or uncertain.
"""

    response1 = client.models.generate_content(
        model=model_name,
        contents=prompt1,
        config=config,
    )
    text1 = _extract_text_from_response(response1)
    if isinstance(text1, str) and text1.strip():
        usage = build_usage_from_response(response1, model=model_name)
        client.close()
        return text1.strip(), response1, usage

    # ---------- Stage 2: context-only neutral summary ---------- #
    prompt2 = f"""
You will be given a context about oncology biomarkers, cancer types and therapies.

Your task is to write a short, neutral summary (1-2 paragraphs) of the evidence in the context
that is relevant to the following topic:

    {question}

IMPORTANT:
- Do NOT give recommendations or advice.
- Do NOT say that any therapy "should be used" or "is indicated".
- ONLY describe what the studies in the context report (designs, populations, outcomes).

Context:
{ctx}
"""

    response2 = client.models.generate_content(
        model=model_name,
        contents=prompt2,
        config=config,
    )
    text2 = _extract_text_from_response(response2)
    if isinstance(text2, str) and text2.strip():
        usage = build_usage_from_response(response2, model=model_name)
        client.close()
        return text2.strip(), response2, usage

    # ---------- Stage 3: fallback to model knowledge only ---------- #
    # Here we explicitly do NOT use the RAG context, because it seems to be
    # causing empty outputs in some cases (likely a safety interaction).
    prompt3 = f"""
You are an oncology research assistant.

Answer the following question using your own general knowledge of oncology.
Do NOT give patient-specific treatment recommendations.
Explain the evidence in a research/educational way (biomarkers, trials, outcomes).

Question:
{question}
"""

    response3 = client.models.generate_content(
        model=model_name,
        contents=prompt3,
        config=config,
    )
    text3 = _extract_text_from_response(response3)
    client.close()

    if isinstance(text3, str) and text3.strip():
        # Label clearly that this was not context-grounded.
        usage = build_usage_from_response(response3, model=model_name)
        return (
            "[Fallback: answer generated from model knowledge, "
            "not restricted to the RAG context.]\n\n"
            + text3.strip()
        ), response3, usage

    # ---------- Last resort ---------- #
    return (
        "[RAG] Model returned no textual output for this question, even after "
        "a simple fallback summarization prompt and a model-knowledge fallback. "
        "This strongly suggests a safety filter issue for this question/context "
        "combination."
    ), None, None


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
        default=10000,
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
    print((answer or "").strip())
    print("===== END ANSWER =====")


if __name__ == "__main__":
    main()
