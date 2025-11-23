// cypher/schema.cypher
// Minimal schema for GraphRAG Cancer

// Gene nodes: unique by symbol
CREATE CONSTRAINT gene_symbol_unique IF NOT EXISTS
FOR (g:Gene)
REQUIRE g.symbol IS UNIQUE;

// Variant nodes: unique by name
CREATE CONSTRAINT variant_name_unique IF NOT EXISTS
FOR (v:Variant)
REQUIRE v.name IS UNIQUE;

// CancerType nodes: unique by name
CREATE CONSTRAINT cancer_type_name_unique IF NOT EXISTS
FOR (c:CancerType)
REQUIRE c.name IS UNIQUE;

// Drug nodes: unique by name
CREATE CONSTRAINT drug_name_unique IF NOT EXISTS
FOR (d:Drug)
REQUIRE d.name IS UNIQUE;

// Biomarker nodes: unique by name
CREATE CONSTRAINT biomarker_name_unique IF NOT EXISTS
FOR (b:Biomarker)
REQUIRE b.name IS UNIQUE;

// EvidenceItem nodes: unique by internal evidence_id
CREATE CONSTRAINT evidence_item_id_unique IF NOT EXISTS
FOR (e:EvidenceItem)
REQUIRE e.evidence_id IS UNIQUE;

// Ensure each Source node has a unique source_id (for CIViC sources and others)
CREATE CONSTRAINT source_unique_id IF NOT EXISTS
FOR (s:Source)
REQUIRE s.source_id IS UNIQUE;
