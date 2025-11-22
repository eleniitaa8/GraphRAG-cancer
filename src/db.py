# src/db.py
"""
Simple Neo4j connection helper + test.

Usage (from project root):
    python -m src.db
"""

from neo4j import GraphDatabase

# For Sprint 2 we hardcode this since it's a local dev setup.
# Later we can move these to environment variables or a config file.
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "neo4j123"


def get_driver():
    """Create and return a Neo4j driver."""
    return GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


def test_connection_and_list_genes():
    """Verify connectivity and print all Gene symbols."""
    with get_driver() as driver:
        # This will raise an error if it cannot connect
        driver.verify_connectivity()
        print("✅ Connected to Neo4j via Python!")

        # Run a simple query: list all Gene nodes
        result = driver.execute_query(
            """
            MATCH (g:Gene)
            RETURN g.symbol AS symbol
            ORDER BY symbol
            """,
            database_="neo4j",  # default DB name
        )

        print("Genes in the database:")
        for record in result.records:
            print(" -", record["symbol"])


if __name__ == "__main__":
    test_connection_and_list_genes()
