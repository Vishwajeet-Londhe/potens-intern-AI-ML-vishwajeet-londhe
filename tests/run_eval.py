import os
import json
from typing import List, Dict, Any

from app.rag.vector_store import VectorStoreManager

def run_retrieval_evaluation(eval_set_path: str = "tests/eval_set.json", top_k: int = 5):
    """
    Runs search evaluation over the test dataset and prints key IR metrics.
    """
    if not os.path.exists(eval_set_path):
        print(f"Error: Evaluation set not found at {eval_set_path}")
        return

    with open(eval_set_path, "r", encoding="utf-8") as f:
        eval_cases = json.load(f)

    db = VectorStoreManager()
    
    # Auto-ingest if database is empty
    docs = db.get_all_documents()
    if not docs:
        print("Vector database is empty! Ingesting documents before evaluation...")
        doc_dir = os.path.join("data", "documents")
        db.ingest_directory(doc_dir)
        docs = db.get_all_documents()
        print(f"Database populated with documents: {docs}\n")

    print(f"Starting retrieval evaluation on {len(eval_cases)} cases (Top-K={top_k})...\n")

    hits_at_1 = 0
    hits_at_3 = 0
    hits_at_5 = 0
    reciprocal_ranks = []
    
    detailed_results = []

    print(f"{'ID':<3} | {'Query':<50} | {'Expected Src/Page':<35} | {'Rank Found':<10} | {'Score':<6}")
    print("-" * 115)

    for case in eval_cases:
        case_id = case["id"]
        query = case["query"]
        expected_doc = case["expected_document"]
        expected_page = case["expected_page"]

        # Run vector search
        search_results = db.search(query, top_k=top_k)

        # Find if the expected document and page are in the results
        found_rank = -1
        found_score = 0.0
        
        for idx, result in enumerate(search_results):
            res_meta = result["metadata"]
            if (res_meta["source_file"].lower() == expected_doc.lower() and 
                res_meta["page_number"] == expected_page):
                found_rank = idx + 1  # 1-indexed rank
                found_score = result["score"]
                break

        # Calculate metrics
        if found_rank == 1:
            hits_at_1 += 1
            hits_at_3 += 1
            hits_at_5 += 1
            reciprocal_ranks.append(1.0)
        elif found_rank == 2 or found_rank == 3:
            hits_at_3 += 1
            hits_at_5 += 1
            reciprocal_ranks.append(1.0 / found_rank)
        elif found_rank == 4 or found_rank == 5:
            hits_at_5 += 1
            reciprocal_ranks.append(1.0 / found_rank)
        else:
            reciprocal_ranks.append(0.0)

        rank_str = str(found_rank) if found_rank != -1 else "NOT FOUND"
        score_str = f"{found_score:.3f}" if found_rank != -1 else "N/A"
        
        # Truncate query for neat display
        trunc_query = query[:47] + "..." if len(query) > 50 else query
        expected_ref = f"{expected_doc} (P{expected_page})"
        
        print(f"{case_id:<3} | {trunc_query:<50} | {expected_ref:<35} | {rank_str:<10} | {score_str:<6}")

        detailed_results.append({
            "id": case_id,
            "query": query,
            "expected": expected_ref,
            "rank_found": found_rank,
            "score": found_score if found_rank != -1 else None,
            "retrieved_ranks": [
                f"{r['metadata']['source_file']} (P{r['metadata']['page_number']}) [score: {r['score']:.3f}]"
                for r in search_results
            ]
        })

    # Summary calculations
    total_cases = len(eval_cases)
    recall_at_1 = hits_at_1 / total_cases
    recall_at_3 = hits_at_3 / total_cases
    recall_at_5 = hits_at_5 / total_cases
    mrr = sum(reciprocal_ranks) / total_cases

    print("-" * 115)
    print("\nRETRIEVAL PERFORMANCE METRICS:")
    print(f"Recall @ 1: {recall_at_1:.2%} ({hits_at_1}/{total_cases})")
    print(f"Recall @ 3: {recall_at_3:.2%} ({hits_at_3}/{total_cases})")
    print(f"Recall @ 5: {recall_at_5:.2%} ({hits_at_5}/{total_cases})")
    print(f"Mean Reciprocal Rank (MRR): {mrr:.4f}")
    print("-" * 115)

    # Save results to a json file
    output_data = {
        "metrics": {
            "recall_at_1": recall_at_1,
            "recall_at_3": recall_at_3,
            "recall_at_5": recall_at_5,
            "mrr": mrr
        },
        "details": detailed_results
    }
    
    with open("tests/eval_results.json", "w", encoding="utf-8") as out:
        json.dump(output_data, out, indent=2)
    print("Evaluation results saved to tests/eval_results.json\n")

if __name__ == "__main__":
    run_retrieval_evaluation()
