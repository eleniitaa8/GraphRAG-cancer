# src/check_civic.py
"""
Quick sanity-check script for the CIViC GraphQL API.

- Queries evidenceItems filtered by molecularProfileName ~= gene symbol
- Prints a few fields so we can see that the API is working.

Run:
    python -m src.check_civic
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import requests

CIVIC_GRAPHQL_URL = "https://civicdb.org/api/graphql"

# NOTE:
# - We declare $symbol and $first as variables.
# - We actually USE them in evidenceItems(...).
# - We request name, significance, variantHgvs, etc., so printing works.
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


def run_query(query: str, variables: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Execute a GraphQL query against the CIViC endpoint."""
    resp = requests.post(
        CIVIC_GRAPHQL_URL,
        json={"query": query, "variables": variables or {}},
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()

    if "errors" in data and data["errors"]:
        # Bubble up GraphQL errors with full content so we can see what's wrong
        raise RuntimeError(f"GraphQL errors: {data['errors']}")

    return data["data"]


def fetch_evidence_for_symbol(symbol: str, first: int = 5) -> List[Dict[str, Any]]:
    """Fetch a few EvidenceItems whose molecularProfileName contains the gene symbol."""
    data = run_query(
        EVIDENCE_FOR_SYMBOL_QUERY,
        variables={"symbol": symbol, "first": first},
    )
    return data["evidenceItems"]["nodes"]


def main() -> None:
    for symbol in ["EGFR", "BRAF"]:
        print(f"\n========== Evidence items for {symbol} ==========\n")

        try:
            items = fetch_evidence_for_symbol(symbol, first=5)
        except Exception as exc:  # noqa: BLE001
            print(f"Error while fetching evidence for {symbol}: {exc}")
            continue

        if not items:
            print("No evidence items returned.")
            continue

        for item in items:
            mp = item.get("molecularProfile") or {}
            disease = item.get("disease") or {}
            therapies = item.get("therapies") or []
            therapy_names = ", ".join(t.get("name", "?") for t in therapies) or "None"

            print(f"- EvidenceItem {item.get('id')}: {item.get('name')}")
            print(
                "  type/level/significance: "
                f"{item.get('evidenceType')} / "
                f"{item.get('evidenceLevel')} / "
                f"{item.get('significance')}"
            )
            print(f"  status: {item.get('status')}")
            print(f"  molecular profile: {mp.get('name')}")
            print(f"  disease: {disease.get('name')} (DOID={disease.get('doid')})")
            print(f"  therapies: {therapy_names}")
            
            print()


if __name__ == "__main__":
    main()
