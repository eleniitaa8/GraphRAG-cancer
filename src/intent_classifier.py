# src/intent_classifier.py
from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict

from dotenv import load_dotenv
from google import genai

from .query_types import QueryIntent, QueryType, EntityMap, normalize_query_type

# Ensure .env is loaded so GEMINI_API_KEY is available
load_dotenv()

# You can tweak this model name later if needed
DEFAULT_INTENT_MODEL = "gemini-2.5-flash"


_INTENT_SYSTEM_PROMPT = """
You are an intent classifier and entity extractor for an oncology-focused assistant
backed by a Neo4j knowledge graph.

Your job is to:
1) Classify the user's question into ONE of these query types:
   - LOCAL: Questions about a single entity or simple fact.
     Examples:
       - "What is EGFR L858R?"
       - "Explain the significance of BRAF V600E in melanoma."
   - STRUCTURAL: Questions asking to LIST or ENUMERATE things directly from the graph.
     Examples:
       - "List variants of EGFR."
       - "Which drugs target BRAF V600E?"
       - "Show me all cancer types associated with EGFR exon 19 deletions."
   - RELATIONAL: Questions about relationships between multiple entities, often multi-hop.
     Examples:
       - "Which EGFR resistance mutations are associated with second-line therapies?"
       - "How do BRAF inhibitors interact with EGFR mutations in lung cancer?"
   - GLOBAL: Broad comparison, overview or synthesis questions across multiple entities,
             diseases, or strategies.
     Examples:
       - "Compare targeted therapies for EGFR-mutant NSCLC and BRAF-mutant melanoma."
       - "Give an overview of biomarkers used to guide targeted therapies in lung cancer."
   - EXPLORATORY: Open-ended or discovery-style questions that ask to explore the graph
                  around some pivot entity or concept.
     Examples:
       - "Show related biomarkers and cancers around EGFR exon 19 deletions."
       - "What other biomarkers are connected to BRAF in melanoma?"
   - UNKNOWN: If the question does not fit clearly in the above or is out of scope.

2) Extract entities from the question where they are CLEARLY mentioned.
   Use these keys in the 'entities' map WHEN APPLICABLE:
     - "gene": list of gene symbols (e.g. ["EGFR", "BRAF"])
     - "variant": variant names without gene if used alone (e.g. ["L858R", "V600E"])
     - "biomarker": combined gene+variant or named biomarker (e.g. ["EGFR L858R"])
     - "drug": drug names (e.g. ["Erlotinib", "Gefitinib"])
     - "cancer_type": cancer or disease terms (e.g. ["NSCLC", "melanoma"])
   If you are not sure about an entity, DO NOT GUESS. Simply omit it.

3) Return a SINGLE JSON object with the following fields:
   - "type": one of "LOCAL", "STRUCTURAL", "RELATIONAL", "GLOBAL", "EXPLORATORY", "UNKNOWN"
   - "entities": an object mapping entity_type -> list of strings
   - "raw_question": the original user question
   - "notes": a short optional string explaining your reasoning or any uncertainty

IMPORTANT:
- The output MUST be valid JSON.
- Do NOT include any explanation outside the JSON.
- If something is not applicable, you may omit the field or use an empty list/object.
"""


def _get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in environment or .env")
    return genai.Client(api_key=api_key)


def _build_prompt(question: str) -> str:
    # Simple concatenation of instructions + question
    return _INTENT_SYSTEM_PROMPT + "\n\nUser question:\n" + question.strip()


def _extract_json(text: str) -> Dict[str, Any]:
    """
    Try to parse a JSON object from the model's text.

    We FIRST try json.loads directly. If that fails, we do a naive
    substring search between the first '{' and the last '}'.
    """
    text = text.strip()

    # Easiest case: response is pure JSON
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Fallback: try to grab the first {...} block
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        snippet = text[start : end + 1]
        try:
            return json.loads(snippet)
        except json.JSONDecodeError:
            pass

    # If everything fails, return an empty dict
    return {}


def classify_question(question: str) -> QueryIntent:
    """
    Classify a free-text question into a QueryIntent using Gemini.
    """
    client = _get_client()
    prompt = _build_prompt(question)

    # Low temperature: we want stable, non-creative output
    response = client.models.generate_content(
        model=DEFAULT_INTENT_MODEL,
        contents=prompt,
        config={"temperature": 0.0, "max_output_tokens": 512},
    )

    # The google-genai client exposes the main text as `response.text`
    raw_text = response.text or ""
    raw_obj = _extract_json(raw_text)

    # Build a safe QueryIntent with defaults
    entities: EntityMap = {}

    raw_entities = raw_obj.get("entities") or {}
    if isinstance(raw_entities, dict):
        for key, value in raw_entities.items():
            if isinstance(value, list):
                cleaned = [str(v).strip() for v in value if str(v).strip()]
                if cleaned:
                    entities[str(key)] = cleaned
            elif isinstance(value, str) and value.strip():
                entities[str(key)] = [value.strip()]

    qtype_enum: QueryType = normalize_query_type(raw_obj.get("type"))
    notes = raw_obj.get("notes")
    if notes is not None:
        notes = str(notes)

    intent: QueryIntent = {
        "type": qtype_enum.value,  # store as canonical string
        "entities": entities,
        "raw_question": question,
    }
    if notes:
        intent["notes"] = notes

    return intent


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Classify an oncology question into a query type and entities."
    )
    parser.add_argument(
        "--question",
        "-q",
        required=True,
        help="User question to classify (e.g. 'List variants of EGFR')",
    )

    args = parser.parse_args()
    question: str = args.question

    intent = classify_question(question)
    print(json.dumps(intent, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    _cli()
