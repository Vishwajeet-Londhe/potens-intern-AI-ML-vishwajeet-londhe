from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from app.llm.gemini_client import GeminiClient

# Define schemas for structured reranking output
class ChunkRelevance(BaseModel):
    index: int = Field(description="The 0-based index of the candidate chunk as provided in the input prompt.")
    relevance_score: float = Field(description="Relevance score from 0.0 (completely irrelevant) and 1.0 (highly relevant and directly answers the query).")
    reasoning: str = Field(description="Brief explanation of why this chunk is relevant or irrelevant to the query.")

class RerankResponse(BaseModel):
    ranked_chunks: List[ChunkRelevance]

class LLMReranker:
    def __init__(self, client: Optional[GeminiClient] = None):
        # Default to a new GeminiClient if none is provided
        self.client = client or GeminiClient()

    def rerank(self, query: str, chunks: List[Dict[str, Any]], top_n: int = 3) -> List[Dict[str, Any]]:
        """
        Reranks a list of retrieved chunks relative to the user query.
        Returns the top_n most relevant chunks.
        """
        if not chunks:
            return []
        if len(chunks) == 1:
            return chunks[:top_n]

        # Format candidates for the prompt
        candidates_str = ""
        for idx, chunk in enumerate(chunks):
            source = chunk["metadata"].get("source_file", "Unknown")
            page = chunk["metadata"].get("page_number", "Unknown")
            snippet = chunk["text"]
            candidates_str += f"Candidate Index: {idx}\nSource: {source} (Page {page})\nContent: {snippet}\n{'-'*40}\n"

        prompt = f"""
You are a precision search assistant. Your task is to evaluate the relevance of the following candidate document chunks to the user's search query.

User Query: "{query}"

Analyze each candidate document chunk carefully. Assess whether it contains information that directly helps answer the user query.
For each candidate chunk:
1. Provide the candidate index.
2. Rate its relevance score from 0.0 to 1.0.
3. Provide a brief 1-sentence reasoning for the score.

Candidate Chunks:
{candidates_str}
"""

        system_instruction = "You are a precise document retrieval reranker. Evaluate search relevance objectively. Only rank chunks that are provided."

        try:
            # Call Gemini to get a structured JSON response
            response = self.client.generate_structured(
                prompt=prompt,
                response_schema=RerankResponse,
                system_instruction=system_instruction,
                temperature=0.0 # Force deterministic evaluation
            )
            
            # Create a mapping of index to relevance score
            relevance_map = {}
            for item in response.ranked_chunks:
                relevance_map[item.index] = {
                    "score": item.relevance_score,
                    "reasoning": item.reasoning
                }
                
            # Rerank and enrich chunks with LLM scores and reasoning
            reranked_chunks = []
            for idx, chunk in enumerate(chunks):
                llm_data = relevance_map.get(idx, {"score": 0.0, "reasoning": "No LLM score returned"})
                # We can combine the vector search score and LLM relevance score,
                # or just sort by the LLM relevance score. LLM score is generally much more accurate.
                chunk_copy = chunk.copy()
                chunk_copy["rerank_score"] = llm_data["score"]
                chunk_copy["rerank_reasoning"] = llm_data["reasoning"]
                reranked_chunks.append(chunk_copy)
                
            # Sort descending by rerank score, with vector similarity as a tie-breaker
            reranked_chunks.sort(key=lambda x: (x["rerank_score"], x["score"]), reverse=True)
            
            # Return top N results
            return reranked_chunks[:top_n]
            
        except Exception as e:
            print(f"Error during LLM reranking: {e}. Falling back to original retrieval order.")
            # Fallback: return original retrieval results up to top_n
            return chunks[:top_n]

# Quick verification if run directly
if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    
    reranker = LLMReranker()
    test_query = "What are the rules for requesting sick leave?"
    test_chunks = [
        {
            "id": "1",
            "text": "Sick leave requires a medical certificate if it exceeds 3 consecutive days. Employees must notify HR on the first day of absence.",
            "metadata": {"source_file": "Leave Policy.pdf", "page_number": 2},
            "score": 0.82
        },
        {
            "id": "2",
            "text": "The company offers annual performance bonuses based on individual KPI achievements and overall company profitability.",
            "metadata": {"source_file": "Employee Handbook.pdf", "page_number": 12},
            "score": 0.51
        },
        {
            "id": "3",
            "text": "Casual leaves can be taken up to a maximum of 2 days at a time. Prior approval is required from the line manager.",
            "metadata": {"source_file": "Leave Policy.pdf", "page_number": 1},
            "score": 0.73
        }
    ]
    
    res = reranker.rerank(test_query, test_chunks, top_n=2)
    print("Reranked results:")
    for r in res:
        print(f"ID: {r['id']}, Rerank Score: {r['rerank_score']}, Reasoning: {r['rerank_reasoning']}")
        print(f"Text: {r['text']}")
        print()
