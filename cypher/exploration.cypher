// cypher/exploration.cypher

// 1) List all genes
MATCH (g:Gene)
RETURN g.symbol AS symbol,
       g.name   AS name,
       g.hgnc_id AS hgnc_id
ORDER BY symbol;

// 2) List all cancer types
MATCH (c:CancerType)
RETURN c.name       AS cancer_type,
       c.short_name AS short_name,
       c.ncit_id    AS ncit_id
ORDER BY cancer_type;

// 3) Given a gene, find drugs connected via variants/biomarkers/evidence
:param gene_symbol => 'EGFR';

MATCH (g:Gene {symbol: $gene_symbol})
      <-[:IN_GENE]-(v:Variant)
      <-[:HAS_VARIANT]-(b:Biomarker)
      <-[:ABOUT_BIOMARKER]-(e:EvidenceItem)
      -[:INVOLVES_DRUG]->(d:Drug)
RETURN g.symbol AS gene,
       v.name   AS variant,
       b.name   AS biomarker,
       collect(DISTINCT d.name) AS drugs,
       collect(DISTINCT e.statement) AS evidence
ORDER BY variant;

// 4) All biomarkers and their diseases + drugs
MATCH (b:Biomarker)
OPTIONAL MATCH (b)-[:ASSOCIATED_WITH_CANCER]->(c:CancerType)
OPTIONAL MATCH (b)<-[:ABOUT_BIOMARKER]-(e:EvidenceItem)-[:INVOLVES_DRUG]->(d:Drug)
RETURN b.name AS biomarker,
       b.biomarker_type AS type,
       collect(DISTINCT c.short_name) AS cancer_types,
       collect(DISTINCT d.name) AS drugs
ORDER BY biomarker;

// 5) Visualize full neighborhood around a given gene
:param gene_symbol => 'BRAF';

MATCH p = (g:Gene {symbol: $gene_symbol})
          <-[:IN_GENE]-(:Variant)
          <-[:HAS_VARIANT]-(:Biomarker)
          <-[:ABOUT_BIOMARKER]-(:EvidenceItem)-[:INVOLVES_DRUG]->(:Drug)
RETURN p;
