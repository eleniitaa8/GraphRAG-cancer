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
   - LOCAL        = question about a single entity or simple fact
                    e.g. "What is EGFR L858R?", "Summarize targeted therapies for BRAF V600E in melanoma."
   - STRUCTURAL   = list / describe entities and relationships directly from graph structure
                    e.g. "List variants of EGFR", "Which drugs target BRAF V600E?"
   - RELATIONAL   = question about relationships between multiple entities or biomarker–drug–disease,
                    especially "what evidence" or "predicts response"
                    e.g. "What evidence links EGFR L858R to response to TKIs in NSCLC?"
   - GLOBAL       = high-level comparison or global sensemaking across groups
                    e.g. "Compare targeted therapies for EGFR-mutant NSCLC vs BRAF-mutant melanoma."
   - EXPLORATORY  = discovery-style or open-ended exploration around a focus entity
                    e.g. "Show related biomarkers and cancers around EGFR exon 19 deletions."
   - UNKNOWN      = ONLY if the question is out of scope (not oncology/biomedical)
                    OR truly impossible to classify.

2. Extract KEY ENTITIES mentioned in the question when they are clearly present:
   - gene:        list of gene symbols, e.g. ["EGFR", "BRAF"]
   - biomarker:   list of biomarker or variant phrases, e.g. ["EGFR L858R", "BRAF V600E", "EGFR exon 19 deletions"]
   - drug:        list of drugs or regimens, e.g. ["Erlotinib", "Osimertinib"]
   - cancer_type: list of cancer types, e.g. ["NSCLC", "melanoma"]

3. Optionally add a short free-text "notes" field explaining your decision.

CRUCIAL RULES:
- ALWAYS choose exactly one query type.
- UNKNOWN should be VERY RARE. Do NOT use UNKNOWN for valid oncology questions that mention genes, variants, drugs, or cancers.
- Prefer:
  - STRUCTURAL for "list", "which", "show all", "what are the" + entities/relationships.
  - RELATIONAL for "what evidence", "predicts response", "associated with response", "correlated with", etc.
  - LOCAL for "what is", "summarize", "describe" focused on ONE biomarker/gene/cancer or a narrow combination.
  - GLOBAL for broad comparisons across multiple genes/cancers/therapies (e.g. "vs", "compare").
  - EXPLORATORY for "show related", "explore", "network around", "nearby" entities.

If the query clearly involves oncology entities (genes, variants, cancers, drugs),
YOU MUST pick one of: LOCAL, STRUCTURAL, RELATIONAL, GLOBAL, or EXPLORATORY.
Do NOT return UNKNOWN in those cases.

--------------------
EXAMPLES
--------------------

Example 1
Question: "List variants of EGFR."

Output:
{
  "type": "STRUCTURAL",
  "entities": {
    "gene": ["EGFR"],
    "biomarker": [],
    "drug": [],
    "cancer_type": []
  },
  "notes": "Asks to list variants for a single gene using graph structure."
}

Example 2
Question: "What evidence is there that EGFR L858R predicts response to tyrosine kinase inhibitors in NSCLC?"

Output:
{
  "type": "RELATIONAL",
  "entities": {
    "gene": ["EGFR"],
    "biomarker": ["EGFR L858R"],
    "drug": ["tyrosine kinase inhibitors"],
    "cancer_type": ["NSCLC"]
  },
  "notes": "Evidence-style question linking variant, drug class, and cancer type."
}

Example 3
Question: "Summarize targeted therapies for BRAF V600E in melanoma."

Output:
{
  "type": "LOCAL",
  "entities": {
    "gene": ["BRAF"],
    "biomarker": ["BRAF V600E"],
    "drug": [],
    "cancer_type": ["melanoma"]
  },
  "notes": "Focused summary for a single biomarker in a specific cancer."
}

Example 4
Question: "Show related biomarkers and cancer types associated with EGFR exon 19 deletions."

Output:
{
  "type": "EXPLORATORY",
  "entities": {
    "gene": ["EGFR"],
    "biomarker": ["EGFR exon 19 deletions"],
    "drug": [],
    "cancer_type": []
  },
  "notes": "Exploratory discovery around a focus biomarker."
}

Example 5
Question: "Compare targeted therapies for EGFR-mutant NSCLC vs BRAF-mutant melanoma."

Output:
{
  "type": "GLOBAL",
  "entities": {
    "gene": ["EGFR", "BRAF"],
    "biomarker": [],
    "drug": [],
    "cancer_type": ["NSCLC", "melanoma"]
  },
  "notes": "High-level comparison across two biomarker/cancer groups."
}

--------------------
OUTPUT FORMAT
--------------------

For the ACTUAL user question, return ONLY a single JSON object with the keys:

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

Do NOT include any explanation outside the JSON object.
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

def _heuristic_adjust_type(
    qtype: QueryType,
    question: str,
    entities: Dict[str, Any],
) -> QueryType:
    """
    If the model returned UNKNOWN but the question clearly matches a pattern,
    adjust the type using simple heuristic rules.

    This is a safeguard so valid oncology questions rarely end up as UNKNOWN.
    """
    if qtype is not QueryType.UNKNOWN:
        return qtype

    q = question.lower()

    # RELATIONAL: "what evidence", "predicts response", "associated with response"
    if "what evidence" in q or "evidence is there" in q or "predicts response" in q:
        return QueryType.RELATIONAL

    # STRUCTURAL: list-style questions about variants/drugs/cancers
    if any(w in q for w in ["list ", "list all", "which ", "what are the"]):
        if any(
            term in q
            for term in [
                "variant",
                "variants",
                "mutation",
                "mutations",
                "biomarker",
                "biomarkers",
                "drug",
                "drugs",
                "therapy",
                "therapies",
                "cancer type",
                "cancer types",
            ]
        ):
            return QueryType.STRUCTURAL

    # GLOBAL: broad comparisons
    if " compare " in q or "compare " in q or " vs " in q or " versus " in q:
        return QueryType.GLOBAL

    # EXPLORATORY: "show related", "explore", "around", "nearby", "network"
    if any(
        phrase in q
        for phrase in [
            "show related",
            "explore",
            "around",
            "nearby",
            "network",
        ]
    ):
        return QueryType.EXPLORATORY

    # LOCAL: fallback for fairly focused, single-entity summaries
    # If it mentions a gene/variant and asks to "summarize", "describe", or "what is"
    if any(w in q for w in ["what is", "summarize", "describe", "give an overview"]):
        # Very simple check for gene-like tokens (ALLCAPS and >=3 chars)
        tokens = question.split()
        has_gene_like = any(
            t.isupper() and len(t) >= 3 and t.isalpha() for t in tokens
        )
        if has_gene_like:
            return QueryType.LOCAL

    # If none matched, keep UNKNOWN.
    return qtype

def _postprocess_intent(raw: Dict[str, Any], question: str) -> QueryIntent:
    raw_type = raw.get("type") or raw.get("query_type") or "UNKNOWN"
    qtype = normalize_query_type(str(raw_type))

    entities = raw.get("entities") or raw.get("entity_map") or {}
    if not isinstance(entities, dict):
        entities = {}

    # Apply heuristic overrides if the model said UNKNOWN
    qtype = _heuristic_adjust_type(qtype, question, entities)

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
        config=types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=256,
            response_mime_type="application/json",
        ),
    )

    # When response_mime_type="application/json", response.text should already be JSON.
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
