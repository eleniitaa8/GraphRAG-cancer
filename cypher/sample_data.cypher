// cypher/sample_data.cypher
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
// Relationships
// ------------------------

// Variants in genes
MERGE (egfr_l858r)-[:IN_GENE]->(egfr);
MERGE (braf_v600e)-[:IN_GENE]->(braf);

// Biomarkers to variants
MERGE (bm_egfr)-[:HAS_VARIANT]->(egfr_l858r);
MERGE (bm_braf)-[:HAS_VARIANT]->(braf_v600e);

// Biomarkers to cancer types
MERGE (bm_egfr)-[:ASSOCIATED_WITH_CANCER]->(nsclc);
MERGE (bm_braf)-[:ASSOCIATED_WITH_CANCER]->(mel);

// Evidence about biomarkers
MERGE (e1)-[:ABOUT_BIOMARKER]->(bm_egfr);
MERGE (e2)-[:ABOUT_BIOMARKER]->(bm_braf);

// Evidence involving drugs
MERGE (e1)-[:INVOLVES_DRUG]->(gef);
MERGE (e1)-[:INVOLVES_DRUG]->(erl);
MERGE (e2)-[:INVOLVES_DRUG]->(dab);
MERGE (e2)-[:INVOLVES_DRUG]->(tram);

// Evidence in disease
MERGE (e1)-[:IN_DISEASE]->(nsclc);
MERGE (e2)-[:IN_DISEASE]->(mel);
