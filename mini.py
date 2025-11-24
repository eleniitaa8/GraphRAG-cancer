from src.query_types import QueryIntent
from src.strategies.relational import answer_relational

# Simulate a typical relational question
intent: QueryIntent = {
    "type": "RELATIONAL",
    "entities": {
        "gene": ["EGFR"],
        "biomarker": ["EGFR L858R"],
        "drug": ["osimertinib"],
        "cancer_type": ["NSCLC"],
    },
    "raw_question": "What evidence links EGFR L858R to osimertinib in NSCLC?",
}

print("=== shortest_path ===")
print(answer_relational(intent, strategy="shortest_path", max_hops=4, max_paths=10))
print()

print("=== k_hop_paths ===")
print(answer_relational(intent, strategy="k_hop_paths", max_hops=4, max_paths=10))
print()

print("=== neighborhood ===")
print(answer_relational(intent, strategy="neighborhood", max_hops=4, max_paths=10))
