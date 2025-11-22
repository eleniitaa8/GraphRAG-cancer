# src/db.py
"""
Simple Neo4j connection helper + test.

Usage (from project root):
    python -m src.db
"""

import os
from neo4j import GraphDatabase
from dotenv import load_dotenv

# Load variables from .env into environment
load_dotenv()

# Read config from environment, fallback to sensible local defaults
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "neo4j123")


def get_driver():
    """Create and return a Neo4j driver."""
    return GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


def test_connection_and_list_genes():
    """Verify connectivity and print all Gene symbols."""
    with get_driver() as driver:
        driver.verify_connectivity()
        print("✅ Connected to Neo4j via Python!")
        print(f"Using URI={NEO4J_URI}, USER={NEO4J_USER}")

        result = driver.execute_query(
            """
            MATCH (g:Gene)
            RETURN g.symbol AS symbol
            ORDER BY symbol
            """,
            database_="neo4j",
        )

        print("Genes in the database:")
        for record in result.records:
            print(" -", record["symbol"])


if __name__ == "__main__":
    test_connection_and_list_genes()
