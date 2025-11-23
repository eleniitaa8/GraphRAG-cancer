# src/civic_api.py
"""
Thin wrapper around the CIViC GraphQL API.

Right now we only expose:
- fetch_evidence_for_symbol(symbol, first): accepted evidence items
  whose molecularProfileName contains the gene symbol.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import requests

import os

CIVIC_GRAPHQL_URL = os.getenv("CIVIC_GRAPHQL_URL", "https://civicdb.org/api/graphql")


# Same query you already tested in check_civic.py
EVIDENCE_FOR_SYMBOL_QUERY = """
query EvidenceForSymbol($symbol: String!, $first: Int!) {
  evidenceItems(
    status: ACCEPTED
    molecularProfileName: $symbol
    first: $first
  ) {
    totalCount
    pageInfo {
      endCursor
      hasNextPage
    }
    nodes {
      id
      name
      status

      evidenceType
      evidenceLevel
      evidenceRating
      evidenceDirection
      significance

      molecularProfile {
        id
        name
        link
      }

      phenotypes {
        id
        hpoId
        name
      }

      description

      disease {
        id
        doid
        name
        diseaseAliases
        displayName
      }

      therapies {
        id
        ncitId
        name
        therapyAliases
      }

      source {
        ascoAbstractId
        citationId
        pmcId
        sourceType
        title
      }

      therapyInteractionType
      variantOrigin
    }
  }
}
"""


def run_civic_query(
    query: str,
    variables: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute a GraphQL query against CIViC."""
    resp = requests.post(
        CIVIC_GRAPHQL_URL,
        json={"query": query, "variables": variables or {}},
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()

    if "errors" in data and data["errors"]:
        raise RuntimeError(f"CIViC GraphQL errors: {data['errors']}")

    return data["data"]


def fetch_evidence_for_symbol(symbol: str, first: int = 50) -> List[Dict[str, Any]]:
    """
    Fetch accepted evidence items whose molecularProfileName matches the symbol.

    Example:
        items = fetch_evidence_for_symbol("EGFR", first=20)
    """
    data = run_civic_query(
        EVIDENCE_FOR_SYMBOL_QUERY,
        variables={"symbol": symbol, "first": first},
    )
    return data["evidenceItems"]["nodes"]


# src/civic_api.py

if __name__ == "__main__":
    # Quick manual test: fetch 1 EGFR evidence item and print its source block
    items = fetch_evidence_for_symbol("EGFR", first=1)
    if not items:
        print("No evidence items returned for EGFR.")
    else:
        ev = items[0]
        print("Example evidence id:", ev.get("id"))
        print("Source object:")
        print(ev.get("source"))


