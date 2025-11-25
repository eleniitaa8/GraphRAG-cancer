from src.entity_index import load_entity_index
from src.context_builder import build_local_entity_context, format_hybrid_context_for_local
from src.query_types import QueryIntent

index = load_entity_index("data/exports/entity_documents.jsonl")

intent: QueryIntent = {
    "type": "LOCAL",
    "raw_question": "What is BRAF V600E?",
    "entities": {
        "gene": ["BRAF"],
        "variant": ["V600E"],
        "biomarker": ["BRAF V600E"],
        "cancer_type": ["melanoma"],
    },
}

ctx, dbg = build_local_entity_context(intent, entity_index=index)
print("DEBUG:", dbg)
print("------ CONTEXT ------")
print(format_hybrid_context_for_local(ctx))
