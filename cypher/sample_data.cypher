// cypher/sample_data.cypher (fixed)
// Minimal example dataset for GraphRAG Cancer

// ------------------------
// Genes
// ------------------------
MERGE (egfr:Gene {symbol: "EGFR"})
SET egfr.name = "Epidermal growth factor receptor",
    egfr.hgnc_id = "HGNC:3236";

MERGE (braf:Gene {symbol: "BRAF"})
SET braf.name = "B-Raf proto-oncogene, serine/threonine kinase",
    braf.hgnc_id = "HGNC:1097";

// ------------------------
// Variants
// ------------------------
MERGE (egfr_l858r:Variant {name: "EGFR L858R"})
SET egfr_l858r.hgvs_c = "c.2573T>G",
    egfr_l858r.hgvs_p = "p.Leu858Arg",
    egfr_l858r.variant_type = "missense";

MERGE (braf_v600e:Variant {name: "BRAF V600E"})
SET braf_v600e.hgvs_c = "c.1799T>A",
    braf_v600e.hgvs_p = "p.Val600Glu",
    braf_v600e.variant_type = "missense";

// ------------------------
// Cancer types
// ------------------------
MERGE (nsclc:CancerType {name: "Non-small cell lung carcinoma"})
SET nsclc.ncit_id = "C2926",
    nsclc.short_name = "NSCLC";

MERGE (mel:CancerType {name: "Cutaneous melanoma"})
SET mel.ncit_id = "C3513",
    mel.short_name = "Melanoma";

// ------------------------
// Drugs
// ------------------------
MERGE (gef:Drug {name: "Gefitinib"})
SET gef.drug_class = "EGFR tyrosine kinase inhibitor";

MERGE (erl:Drug {name: "Erlotinib"})
SET erl.drug_class = "EGFR tyrosine kinase inhibitor";

MERGE (dab:Drug {name: "Dabrafenib"})
SET dab.drug_class = "BRAF inhibitor";

MERGE (tram:Drug {name: "Trametinib"})
SET tram.drug_class = "MEK inhibitor";

// ------------------------
// Biomarkers
// ------------------------
MERGE (bm_egfr:Biomarker {name: "EGFR activating mutation"})
SET bm_egfr.biomarker_type = "predictive";

MERGE (bm_braf:Biomarker {name: "BRAF V600E"})
SET bm_braf.biomarker_type = "predictive";

// ------------------------
// Evidence items
// ------------------------
MERGE (e1:EvidenceItem {evidence_id: "E1"})
SET e1.statement = "EGFR L858R in NSCLC is predictive of response to EGFR tyrosine kinase inhibitors",
    e1.evidence_type = "predictive",
    e1.evidence_level = "A",
    e1.source = "Example summary / literature";

MERGE (e2:EvidenceItem {evidence_id: "E2"})
SET e2.statement = "BRAF V600E in melanoma is predictive of response to BRAF inhibitor therapy",
    e2.evidence_type = "predictive",
    e2.evidence_level = "A",
    e2.source = "Example summary / literature";

// ------------------------
// Relationships (IMPORTANT: use MATCH to bind labeled nodes)
// ------------------------

// Variants in genes
MATCH (egfr_l858r:Variant {name: "EGFR L858R"})
MATCH (egfr:Gene {symbol: "EGFR"})
MERGE (egfr_l858r)-[:IN_GENE]->(egfr);

MATCH (braf_v600e:Variant {name: "BRAF V600E"})
MATCH (braf:Gene {symbol: "BRAF"})
MERGE (braf_v600e)-[:IN_GENE]->(braf);

// Biomarkers to variants
MATCH (bm_egfr:Biomarker {name: "EGFR activating mutation"})
MATCH (egfr_l858r:Variant {name: "EGFR L858R"})
MERGE (bm_egfr)-[:HAS_VARIANT]->(egfr_l858r);

MATCH (bm_braf:Biomarker {name: "BRAF V600E"})
MATCH (braf_v600e:Variant {name: "BRAF V600E"})
MERGE (bm_braf)-[:HAS_VARIANT]->(braf_v600e);

// Biomarkers to cancer types
MATCH (bm_egfr:Biomarker {name: "EGFR activating mutation"})
MATCH (nsclc:CancerType {name: "Non-small cell lung carcinoma"})
MERGE (bm_egfr)-[:ASSOCIATED_WITH_CANCER]->(nsclc);

MATCH (bm_braf:Biomarker {name: "BRAF V600E"})
MATCH (mel:CancerType {name: "Cutaneous melanoma"})
MERGE (bm_braf)-[:ASSOCIATED_WITH_CANCER]->(mel);

// Evidence about biomarkers
MATCH (e1:EvidenceItem {evidence_id: "E1"})
MATCH (bm_egfr:Biomarker {name: "EGFR activating mutation"})
MERGE (e1)-[:ABOUT_BIOMARKER]->(bm_egfr);

MATCH (e2:EvidenceItem {evidence_id: "E2"})
MATCH (bm_braf:Biomarker {name: "BRAF V600E"})
MERGE (e2)-[:ABOUT_BIOMARKER]->(bm_braf);

// Evidence involving drugs
MATCH (e1:EvidenceItem {evidence_id: "E1"})
MATCH (gef:Drug {name: "Gefitinib"})
MERGE (e1)-[:INVOLVES_DRUG]->(gef);

MATCH (e1:EvidenceItem {evidence_id: "E1"})
MATCH (erl:Drug {name: "Erlotinib"})
MERGE (e1)-[:INVOLVES_DRUG]->(erl);

MATCH (e2:EvidenceItem {evidence_id: "E2"})
MATCH (dab:Drug {name: "Dabrafenib"})
MERGE (e2)-[:INVOLVES_DRUG]->(dab);

MATCH (e2:EvidenceItem {evidence_id: "E2"})
MATCH (tram:Drug {name: "Trametinib"})
MERGE (e2)-[:INVOLVES_DRUG]->(tram);

// Evidence in disease
MATCH (e1:EvidenceItem {evidence_id: "E1"})
MATCH (nsclc:CancerType {name: "Non-small cell lung carcinoma"})
MERGE (e1)-[:IN_DISEASE]->(nsclc);

MATCH (e2:EvidenceItem {evidence_id: "E2"})
MATCH (mel:CancerType {name: "Cutaneous melanoma"})
MERGE (e2)-[:IN_DISEASE]->(mel);
