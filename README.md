# GraphRAG Cancer – Oncology Knowledge Graph

GraphRAG Cancer is an experiment to build an **oncology-focused knowledge graph** using Neo4j, Docker, and Python. The goal is to model:

- Genes  
- Variants  
- Cancer types  
- Drugs  
- Biomarkers  
- Evidence items  

and then generate **RAG-ready documents** that can be embedded and used in LLM-powered retrieval (e.g. GraphRAG-style workflows).

The graph is currently populated with:

- A small **hand-crafted seed** dataset (EGFR, BRAF, NSCLC, melanoma, etc.).
- A **subset of CIViC** evidence items for selected genes (e.g. EGFR, BRAF) pulled via the CIViC GraphQL API.

---

## Environment & prerequisites

- OS: Windows
- Neo4j 5 running via Docker Compose
- Python with a local virtual environment (`.venv`)
- Editor: VS Code

Python dependencies (installed via `requirements.txt`), including:

- `neo4j`
- `python-dotenv`
- `requests` (for CIViC GraphQL)
- (No `civicpy` – it was avoided due to Windows build issues.)

You must provide a `.env` file (not committed to Git) with at least:

```bash
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=neo4j123
GEMINI_API_KEY=your_key_here
# Optional overrides
INTENT_MODEL=gemini-2.5-flash
GRAPH_RAG_MODEL=gemini-2.5-flash
GRAPH_RAG_TEMPERATURE=0.0
GRAPH_RAG_MAX_OUTPUT_TOKENS=10000
```

---

Repository structure (high level)
---------------------------------

At the project root:

*   docker-compose.yml – runs Neo4j 5 with APOC, exposes ports 7474/7687, and attaches local volumes.
    
*   requirements.txt – Python dependencies.
    
*   .env – Neo4j connection info (ignored by Git).
    
*   README.md – this file.
    

### Neo4j data & Cypher

*   neo4j/
    *   neo4j/data/, neo4j/logs/, neo4j/plugins/ – Docker volumes.
*   cypher/
    *   schema.cypher
        *   Creates constraints and indexes for:
            *   Gene(symbol)
            *   Variant(name)
            *   CancerType(name)
            *   Drug(name)
            *   Biomarker(name)
            *   EvidenceItem(evidence\_id)
    *   sample\_data.cypher
        *   Inserts a **small manual dataset** for EGFR, BRAF, NSCLC, melanoma, a couple of variants and biomarkers, and a few example evidence items.
        *   Uses MERGE everywhere so it is **idempotent**.

### Python source

*   src/
    *   db.py
        *   Loads .env, creates a Neo4j driver (get\_driver()), and exposes a basic connectivity check.
    *   queries.py
        *   High-level query helpers:
            *   get\_all\_genes()
            *   get\_all\_cancer\_types()
            *   get\_drugs\_for\_gene(gene\_symbol)
            *   get\_biomarker\_summaries()
        *   python -m src.queries --list-genespython -m src.queries --list-cancerspython -m src.queries --gene EGFRpython -m src.queries --list-biomarkers
    *   documents.py
        *   Builds **biomarker-centric RAG documents** from the graph:
            *   make\_biomarker\_documents() uses get\_biomarker\_summaries() and produces:
                *   id – stable biomarker-based ID
                *   text – human-readable summary combining biomarker, cancers, drugs, and evidence
                *   metadata – filters such as biomarker type, cancer types, drugs, evidence count, etc.
    *   export.py
        *   Exports those biomarker documents to JSONL:
            *   export\_biomarker\_documents(out\_path)
            *   python -m src.export --biomarkers-out data/exports/biomarker\_documents.jsonl
        *   Output is written under data/exports/ (ignored by Git).
    *   civic\_api.py
        *   Thin wrapper around the **CIViC GraphQL API**:
            *   Uses requests to POST to https://civicdb.org/api/graphql.
            *   Exposes fetch\_evidence\_for\_symbol(symbol: str, first: int) which:
                *   Calls a EvidenceForSymbol GraphQL query.
                *   Fetches **ACCEPTED** evidence items where molecularProfileName matches the gene symbol.
                *   Returns a list of evidence item dicts including:
                    *   Evidence metadata (type, level, direction, significance, rating, status).
                    *   Molecular profile (name, id, link).
                    *   Disease (name, DOID, displayName).
                    *   Therapies (name, ncitId).
                    *   Source info (title, citationId, etc.).
    *   ingest\_civic.py
        *   Implements a **small ETL pipeline** for CIViC → Neo4j.
        *   python -m src.ingest\_civic --genes EGFR,BRAF --first 20
        *   Steps:
            1.  Parse --genes as a comma-separated list of gene symbols (e.g. EGFR,BRAF).
            2.  For each symbol, call fetch\_evidence\_for\_symbol(symbol, first).
            3.  For each CIViC evidence item:
                *   Map to the existing graph schema.
                *   Use Neo4j MERGE to create/update nodes and relationships.
        *   Mapping from CIViC to the graph:
            *   **Gene**
                *   CIViC gene symbol (CLI input) → (:Gene {symbol})
                *   source = "CIViC" on create.
            *   **Biomarker**
                *   CIViC molecularProfile.name → (:Biomarker {name})
                *   biomarker\_type = "molecular\_profile", source = "CIViC" on create.
            *   **Variant**
                *   For now, a variant is created **per molecular profile name**:
                    *   MERGE (v:Variant {name: biomarker\_name})
                    *   v.variant\_type = "unspecified", v.source = "CIViC" on create.
                *   Relationships:
                    *   (v)-\[:IN\_GENE\]->(g:Gene)
                    *   (b:Biomarker)-\[:HAS\_VARIANT\]->(v)
            *   **CancerType**
                *   CIViC disease.name → (:CancerType {name})
                *   doid, short\_name (from displayName), source = "CIViC" on create.
                *   Relationship to biomarker:
                    *   (b:Biomarker)-\[:ASSOCIATED\_WITH\_CANCER\]->(c:CancerType)
            *   **Drug**
                *   CIViC therapies\[\].name → (:Drug {name})
                *   ncit\_id from therapies\[\].ncitId, source = "CIViC" on create.
            *   **EvidenceItem**
                *   CIViC evidence item → (:EvidenceItem {evidence\_id})
                *   Properties: statement (description), evidence\_type, evidence\_level, evidence\_rating, evidence\_direction, significance, status, plus source = "CIViC" on create.
                *   Relationships:
                    *   (e:EvidenceItem)-\[:ABOUT\_BIOMARKER\]->(b:Biomarker)
                    *   (e)-\[:IN\_DISEASE\]->(c:CancerType)
                    *   (e)-\[:INVOLVES\_DRUG\]->(d:Drug) for each therapy.
        *   **DataSource tagging**
            *   All new nodes get source = "CIViC" on create.
            *   All relationships created by the ETL get source = "CIViC" via ON CREATE SET r.source = "CIViC".
            *   MATCH ()-\[r\]->()WHERE r.source = 'CIViC'RETURN type(r), count(\*) ORDER BY count(\*) DESC;
        *   **Logging**
            *   For each gene symbol, the script prints:
                *   Number of evidence items ingested.
                *   Number of Neo4j nodes and relationships created.
                *   Additional per-gene stats:
                    *   distinct biomarkers
                    *   distinct diseases
                    *   distinct drugs
            *   At the end, prints global totals over all genes.

Sprints / current capabilities
------------------------------

### Sprint 1 – Neo4j infra & mini oncology graph

*   Neo4j 5 in Docker with APOC.
    
*   schema.cypher with constraints and indexes.
    
*   sample\_data.cypher with a few hand-crafted nodes and relationships:
    
    *   EGFR, BRAF
        
    *   NSCLC, melanoma
        
    *   Drugs like erlotinib, gefitinib, dabrafenib, trametinib
        
    *   Variants EGFR L858R, BRAF V600E, etc.
        
    *   A couple of biomarker and evidence items.
        

### Sprint 2 – Python query layer

*   db.py – connection helper using Neo4j Python driver.
    
*   queries.py – query helpers + CLI:
    
    *   List genes and cancer types.
        
    *   For a given gene, list connected variants, biomarkers, drugs, and evidence.
        
    *   Produce biomarker-centric summaries used by the document pipeline.
        

### Sprint 3 – Graph → RAG documents

*   documents.py – builds simple text + metadata for each biomarker.
    
*   export.py – exports these documents to JSONL for later embedding/GraphRAG.
    

### Sprint 4 – CIViC ingestion (GraphQL → Neo4j)

*   civic\_api.py – GraphQL-based access to CIViC (no civicpy).
    
*   ingest\_civic.py – ETL that:
    
    *   Fetches a **filtered subset** of CIViC evidence (by gene symbol).
        
    *   Maps CIViC objects to the existing graph schema.
        
    *   Uses MERGE to safely upsert nodes & relationships.
        
    *   Tags CIViC-derived nodes and edges via source = "CIViC".
        
    *   Logs basic stats per gene and overall.
        

Quick start
-----------

### 1\. Start Neo4j

From the project root:

`   docker compose up -d   `

Stop it with:

`   docker compose down   `

You can access the Neo4j Browser at:

*   http://localhost:7474
    

### 2\. Python environment & connectivity

Create/activate your virtualenv and install dependencies:

`   pip install -r requirements.txt   `

Check Neo4j connectivity:

`   python -m src.db   `

### 3\. Load sample schema & data (once)

In Neo4j Browser (http://localhost:7474), run:

`   // Create constraints / indexes  :source cypher/schema.cypher  // Insert small manual dataset  :source cypher/sample_data.cypher   `

### 4\. Ingest CIViC for selected genes

From the project root, with .venv active:

`   python -m src.ingest_civic --genes EGFR,BRAF --first 20   `

This will:

*   Call the CIViC GraphQL API.
    
*   Ingest up to 20 evidence items per gene.
    
*   Merge nodes & relationships into your Neo4j graph.
    
*   Print per-gene and global statistics.
    

### 5\. Explore via Python CLI

List genes:

`   python -m src.queries --list-genes   `

List cancer types:

`   python -m src.queries --list-cancers   `

See drugs and evidence for a given gene:

`   python -m src.queries --gene EGFR  python -m src.queries --gene BRAF   `

List biomarker summaries (cancers, drugs, evidence):

`   python -m src.queries --list-biomarkers   `

### 6\. Build RAG documents and embeddings (GraphRAG pipeline)

Generate biomarker-centric documents and embeddings used by GraphRAG and other LLM backends:

```
python -m src.export --biomarkers-out data/exports/biomarker_documents.jsonl
python -m src.embeddings --input data/exports/biomarker_documents.jsonl --output data/exports/biomarker_embeddings.jsonl
```

### 7\. Sprint 12 demo benchmark (all backends + LLM metrics)

Run the expanded benchmark that exercises STRUCTURAL, GRAPH_RAG, EXPLORATORY, RELATIONAL, and fallback paths. Logs include LLM usage for classifier + backend.

```
python -m src.eval_bench --eval-file eval/queries_sprint12.yaml --top-k 4
```

Outputs:
- Per-query routing (type/backend), latency, and a 500-char answer preview.
- Flags if LLM usage is missing for any LLM-backed strategy.
- Saves detailed records to `logs/eval_results.jsonl` and full runs to `logs/query_runs.jsonl`.

### 8\. Direct strategy CLIs (bypass the intent classifier)

You can exercise each backend directly for debugging and demos:

```
# Structural (no LLM)
python -m src.strategy_cli structural --question "List variants of EGFR" --gene EGFR

# GraphRAG (LOCAL)
python -m src.strategy_cli graph_rag --question "Summarize targeted therapies for BRAF V600E in melanoma."

# Exploratory (graph neighborhood + LLM summary)
python -m src.strategy_cli exploratory --question "Explore biomarkers, genes and drugs related to BRAF-mutant melanoma." --gene BRAF --cancer-type melanoma

# Relational (path-based reasoning)
python -m src.strategy_cli relational --question "Explain how EGFR L858R in NSCLC is related to osimertinib in the knowledge graph."
```

Each CLI prints the answer and, where applicable, backend `LLMUsage` (tokens, cost).
