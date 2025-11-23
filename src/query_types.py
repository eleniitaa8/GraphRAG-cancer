# src/query_types.py
from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional, TypedDict


class QueryType(str, Enum):
    """
    High-level types of questions the system can handle.

    We inherit from `str` so values are easy to serialize / log
    and to compare with LLM outputs.
    """

    LOCAL = "LOCAL"
    STRUCTURAL = "STRUCTURAL"
    RELATIONAL = "RELATIONAL"
    GLOBAL = "GLOBAL"
    EXPLORATORY = "EXPLORATORY"
    UNKNOWN = "UNKNOWN"


# Canonical mapping from entity type -> list of names mentioned in the query.
# Example:
#   {
#       "gene": ["EGFR"],
#       "variant": ["L858R"],
#       "biomarker": ["EGFR L858R"],
#       "drug": ["Osimertinib"],
#       "cancer_type": ["NSCLC"]
#   }
EntityMap = Dict[str, List[str]]


class QueryIntent(TypedDict, total=False):
    """
    Minimal representation of how we interpret a user question.

    - type: high-level query type (stored as string for easier JSON parsing).
    - entities: structured map of detected entities by type.
    - raw_question: original user question.
    - notes: optional human-readable comments from the classifier,
      e.g. how confident it is or why it chose a given type.
    """

    type: str  # should correspond to one of QueryType values
    entities: EntityMap
    raw_question: str
    notes: Optional[str]


def normalize_query_type(value: Optional[str]) -> QueryType:
    """
    Convert a (possibly messy) string from the LLM into a QueryType enum.

    Examples:
        "local" -> QueryType.LOCAL
        "STRUCTURAL" -> QueryType.STRUCTURAL
        "weird" -> QueryType.UNKNOWN
        None -> QueryType.UNKNOWN
    """
    if not value:
        return QueryType.UNKNOWN

    upper = value.upper().strip()

    # First, try matching by enum name (LOCAL, STRUCTURAL, etc.)
    try:
        return QueryType[upper]
    except KeyError:
        # Then, try matching by enum value (also LOCAL, STRUCTURAL, etc.)
        try:
            return QueryType(upper)
        except ValueError:
            return QueryType.UNKNOWN
