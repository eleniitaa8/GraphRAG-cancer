# GraphRAG Cancer – Oncology Knowledge Graph

This project is an experiment to build an oncology-focused knowledge graph (GraphRAG Cancer) using Neo4j, Docker, and Python. The goal is to model genes, variants, cancer types, drugs, biomarkers, and evidence items, and later integrate it with LLM-based retrieval and reasoning.

## Sprint 1 – Goals

- Run Neo4j in Docker.
- Define a minimal graph schema:
  - `Gene`, `Variant`, `CancerType`, `Drug`, `Biomarker`, `EvidenceItem`.
- Insert a few manual example nodes and relationships.
- Run simple Cypher queries to explore the graph.

## Quick start (for later)

Once Docker is configured, you’ll be able to start Neo4j with:

```bash
docker compose up -d
```

And stop it with:

```bash
docker compose down
```

Then run: 
```bash
python -m src.db
```
to connect to your Neo4j. 

Access to localhost in a new webpage so you can see the graphical interface of the Neo4j and interact with your nodes and relationships with different queries.
