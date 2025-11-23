# src/intent_classifier.py
from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, Tuple

from dotenv import load_dotenv
from google import genai
from google.genai import types

from .llm_metrics import LLMUsage, build_usage_from_response
from .query_types import QueryIntent, QueryType, normalize_query_type

load_dotenv()

# You can override this in .env, e.g. INTENT_MODEL=gemini-2.5-flash-lite
DEFAULT_INTENT_MODEL = os.getenv("INTENT_MODEL", "gemini-2.5-flash")

_client: genai.Client | None = None


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client()  # GEMINI_API_KEY picked up from env
    return _client


_INTENT_PROMPT = """You are an intent classifier for an oncology knowledge graph assistant.

The system has:
- A Neo4j graph with nodes: Gene, Variant, Biomarker, CancerType, Drug, EvidenceItem, Source.
- Graph-centric structural queries (Cypher).
- A biomarker-centric GraphRAG engine that can answer many local/relational questions from CIViC-derived evidence.

Your job is, given a SINGLE user question, to:

1. Decide the BEST query type among:
   - LOCAL        = question about a single entity or simple fact (e.g. "What is EGFR L858R?")
   - STRUCTURAL   = list / describe entities and relationships directly from graph structure
                    (e.g. "List variants of EGFR", "Which drugs target BRAF V600E?")
   - RELATIONAL   = question about relationships between multiple entities or biomarker–drug–disease
                    (e.g. "What evidence links EGFR L858R to response to TKIs in NSCLC?")
   - GLOBAL       = high-level comparison or global sensemaking
                    (e.g. "Compare targeted therapies for EGFR-mutant NSCLC vs BRAF-mutant melanoma.")
   - EXPLORATORY  = discovery-style or open-ended exploration around a focus entity
                    (e.g. "Show related biomarkers and cancers around EGFR exon 19 deletions.")
   - UNKNOWN      = if the question is out of scope or you are really unsure.

2. Extract KEY ENTITIES mentioned in the question when they are clearly present:
   - gene:        list of gene symbols, e.g. ["EGFR", "BRAF"]
   - biomarker:   list of biomarker or variant phrases, e.g. ["EGFR L858R", "BRAF V600E"]
   - drug:        list of drugs or regimens, e.g. ["Erlotinib", "Osimertinib"]
   - cancer_type: list of cancer types, e.g. ["NSCLC", "melanoma"]

3. Optionally add a short free-text "notes" field explaining your decision.

Important rules:
- ALWAYS choose exactly one query type.
- If the question is clearly a "list X of Y" style over the graph, prefer STRUCTURAL.
- If it is "what evidence" or "predicts response", or clearly biomarker–drug–disease, prefer RELATIONAL.
- If it is a broad comparison across genes/cancers/therapies, prefer GLOBAL.
- If it's "explore around this focus" without a precise goal, prefer EXPLORATORY.
- If the entities are ambiguous, you can leave the corresponding list empty.

Output format:
Return ONLY a JSON object, no extra text, with the following keys:

{
  "type": "STRUCTURAL | LOCAL | RELATIONAL | GLOBAL | EXPLORATORY | UNKNOWN",
  "entities": {
    "gene": [...],
    "biomarker": [...],
    "drug": [...],
    "cancer_type": [...]
  },
  "notes": "optional short justification"
}
"""


def _build_prompt(question: str) -> str:
    return _INTENT_PROMPT + f'\n\nUser question:\n"{question}"\n'


def _extract_json(text: str) -> Dict[str, Any]:
    """
    Try to parse a JSON object out of the model output.
    The model *should* output only JSON, but we are defensive.
    """
    text = text.strip()

    # First try direct JSON
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    # Fallback: look for the first {...} block
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and start < end:
        candidate = text[start : end + 1]
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

    # If parsing fails (including empty text), return empty dict.
    # The caller will interpret this as UNKNOWN with no entities.
    return {}


def _postprocess_intent(raw: Dict[str, Any], question: str) -> QueryIntent:
    raw_type = raw.get("type") or raw.get("query_type") or "UNKNOWN"
    qtype = normalize_query_type(str(raw_type))

    entities = raw.get("entities") or raw.get("entity_map") or {}
    if not isinstance(entities, dict):
        entities = {}

    notes = raw.get("notes") or raw.get("reasoning")

    intent: QueryIntent = {
        "type": qtype.value,
        "entities": entities,
        "raw_question": question,
    }
    if notes:
        intent["notes"] = str(notes)
    return intent


def classify_question_with_usage(question: str) -> Tuple[QueryIntent, LLMUsage]:
    """
    Run the intent classifier and return (intent, llm_usage).

    llm_usage always has calls=1; token/count/cost fields may be None if usage
    metadata is not available from the SDK.
    """
    client = _get_client()
    prompt = _build_prompt(question)

    response = client.models.generate_content(
        model=DEFAULT_INTENT_MODEL,
        contents=prompt,
        # We *could* request JSON directly with response_mime_type, but the prompt
        # already enforces JSON and we still defensively parse.
        config=types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=256,
        ),
    )

    raw_text = response.text or ""
    raw_obj = _extract_json(raw_text)
    intent = _postprocess_intent(raw_obj, question)

    usage = build_usage_from_response(response, model=DEFAULT_INTENT_MODEL)
    if usage is None:
        # We still know we made one call, but tokens/cost are unknown.
        usage = LLMUsage(
            model=DEFAULT_INTENT_MODEL,
            prompt_tokens=None,
            output_tokens=None,
            total_tokens=None,
            calls=1,
        )

    return intent, usage


def classify_question(question: str) -> QueryIntent:
    """
    Backwards-compatible helper that only returns the QueryIntent.
    Existing callers (including the CLI) can keep using this.
    """
    intent, _usage = classify_question_with_usage(question)
    return intent


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Classify a free-text oncology question into a query type and extract entities."
    )
    parser.add_argument(
        "--question",
        required=True,
        help="User question to classify",
    )
    args = parser.parse_args()

    intent = classify_question(args.question)
    print(json.dumps(intent, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    _cli()
