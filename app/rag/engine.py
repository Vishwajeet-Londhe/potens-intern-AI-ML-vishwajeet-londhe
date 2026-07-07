from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from app.llm.gemini_client import GeminiClient
from app.rag.vector_store import VectorStoreManager
from app.rag.reranker import LLMReranker

# Define structured schemas for answering
class CitationSchema(BaseModel):
    source_file: str = Field(description="The exact filename of the document being cited (e.g. 'Leave Policy.pdf'). Must be one of the source files in the context.")
    page_number: int = Field(description="The 1-based page number where the supporting text is located.")
    snippet: str = Field(description="The exact word-for-word quote or short snippet from the text chunk supporting the answer.")

class AnswerSchema(BaseModel):
    answer: str = Field(description="The detailed answer to the query, written in the same language as the query. If the provided context does not contain enough information to answer the question, explicitly state that the documents do not cover it (written in the query's language). Do not hallucinate.")
    confidence: float = Field(description="Confidence score from 0.0 (docs do not cover the question at all) to 1.0 (the retrieved chunks fully, explicitly, and clearly answer the query).")
    citations: List[CitationSchema] = Field(description="List of specific citations. Leave empty if the answer is that the documents do not cover the question.")

# Define structured schemas for contradictions
class ContradictionSchema(BaseModel):
    has_conflict: bool = Field(description="True if there is a direct policy contradiction or inconsistency between the two documents on this topic.")
    conflict_summary: str = Field(description="A brief summary of the contradiction or alignment.")
    reasoning: str = Field(description="Detailed explanation comparing the stance of both documents on the topic.")
    doc1_supporting_quotes: List[str] = Field(description="Relevant quotes/statements from Document 1 regarding the topic.")
    doc2_supporting_quotes: List[str] = Field(description="Relevant quotes/statements from Document 2 regarding the topic.")


class RAGEngine:
    def __init__(
        self, 
        db_path: str = "data/chroma_db", 
        model_name: str = "gemini-1.5-flash",
        confidence_threshold: float = 0.70
    ):
        self.db = VectorStoreManager(db_path=db_path)
        self.client = GeminiClient(model_name=model_name)
        self.reranker = LLMReranker(client=self.client)
        self.confidence_threshold = confidence_threshold

    def ask(self, query: str, top_k_retrieval: int = 10, top_k_rerank: int = 3) -> Dict[str, Any]:
        """
        Retrieves context, reranks it, generates a structured response,
        validates the citations, and checks confidence thresholds.
        """
        # Step 1: Vector Search (Stage 1 Retrieval)
        retrieved_chunks = self.db.search(query, top_k=top_k_retrieval)
        
        # Step 2: LLM Reranking (Stage 2 Retrieval)
        reranked_chunks = self.reranker.rerank(query, retrieved_chunks, top_n=top_k_rerank)
        
        if not reranked_chunks:
            return {
                "answer": "No documents are currently indexed in the system. Please ingest documents first.",
                "confidence": 0.0,
                "citations": [],
                "requires_human_verification": False,
                "retrieved_chunks": []
            }

        # Step 3: Format Context for generation
        context_str = ""
        for idx, chunk in enumerate(reranked_chunks):
            source = chunk["metadata"].get("source_file", "Unknown")
            page = chunk["metadata"].get("page_number", "Unknown")
            context_str += f"Context Chunk [{idx}]:\nSource File: {source}\nPage: {page}\nContent: {chunk['text']}\n{'-'*40}\n"

        # Step 4: Prompt generation
        prompt = f"""
You are a helpful assistant answering employee questions based ONLY on the provided policy document contexts.

User Query: "{query}"

Contexts:
{context_str}

Instructions:
1. Ground your answer strictly in the provided contexts. 
2. Answer the user in the EXACT SAME LANGUAGE they used to write the query (e.g. if they query in Spanish, answer in Spanish; if English, answer in English).
3. If the provided contexts do not contain enough information to answer the question, or if you are guessing, state explicitly that the documents do not cover this question. Do not hallucinate or use any outside knowledge. If this occurs, set the confidence to 0.0 and leave the citations list empty.
4. For each fact or claim you state in your answer, you MUST provide a corresponding citation. The citation must contain the exact filename (source_file), page number (page_number), and the exact matching text snippet (snippet) from the context.
"""

        system_instruction = (
            "You are a strict, helpful, multilingual corporate Q&A assistant. "
            "You never make up information and only answer using the provided contexts. "
            "Always match the user's language."
        )

        try:
            # Generate structured response from LLM
            llm_res: AnswerSchema = self.client.generate_structured(
                prompt=prompt,
                response_schema=AnswerSchema,
                system_instruction=system_instruction,
                temperature=0.0 # Force low temperature for accuracy
            )
            
            # Step 5: Post-process and Validate Citations
            valid_citations = []
            for cit in llm_res.citations:
                # Basic validation: check if the cited file is actually in the reranked chunks
                source_exists = any(chunk["metadata"]["source_file"].lower() == cit.source_file.lower() for chunk in reranked_chunks)
                if not source_exists:
                    print(f"Filtering hallucinated source citation: {cit.source_file}")
                    continue
                
                # Check if snippet matches or is contained in the text chunks
                snippet_text = cit.snippet.strip().lower()
                matching_chunk = None
                for chunk in reranked_chunks:
                    if chunk["metadata"]["source_file"].lower() == cit.source_file.lower() and chunk["metadata"]["page_number"] == cit.page_number:
                        if snippet_text in chunk["text"].lower():
                            matching_chunk = chunk
                            break
                
                # If the snippet is not an exact match but the page/file are correct, we'll keep it but log it
                if not matching_chunk:
                    print(f"Citation snippet not found exactly in chunk: '{cit.snippet}'. Page: {cit.page_number}")
                
                valid_citations.append({
                    "source_file": cit.source_file,
                    "page_number": cit.page_number,
                    "snippet": cit.snippet
                })

            # Check confidence gating
            requires_human_verification = llm_res.confidence < self.confidence_threshold

            return {
                "answer": llm_res.answer,
                "confidence": round(llm_res.confidence, 2),
                "citations": valid_citations,
                "requires_human_verification": requires_human_verification,
                # Return the retrieved chunks for transparency in the API/UI
                "retrieved_chunks": [
                    {
                        "text": c["text"],
                        "source_file": c["metadata"]["source_file"],
                        "page_number": c["metadata"]["page_number"],
                        "rerank_score": c.get("rerank_score", 0.0),
                        "rerank_reasoning": c.get("rerank_reasoning", "")
                    }
                    for c in reranked_chunks
                ]
            }

        except Exception as e:
            print(f"Error during RAG ask: {e}")
            return {
                "answer": f"An error occurred while answering your question: {str(e)}",
                "confidence": 0.0,
                "citations": [],
                "requires_human_verification": True,
                "retrieved_chunks": []
            }

    def contradict(self, doc_id1: str, doc_id2: str, topic: str) -> Dict[str, Any]:
        """
        Retrieves context on a topic from two specific documents, and analyzes
        if they conflict/contradict each other.
        """
        # Step 1: Retrieve context for the topic, filtered by each document
        chunks_doc1 = self.db.search(topic, top_k=5, filter_docs=[doc_id1])
        chunks_doc2 = self.db.search(topic, top_k=5, filter_docs=[doc_id2])

        if not chunks_doc1 and not chunks_doc2:
            return {
                "has_conflict": False,
                "conflict_summary": f"Could not find any relevant information on the topic '{topic}' in either document.",
                "reasoning": f"No text search matches were found for '{topic}' in {doc_id1} or {doc_id2}.",
                "doc1_supporting_quotes": [],
                "doc2_supporting_quotes": []
            }

        # Step 2: Format context for comparative analysis
        doc1_context = "\n".join([f"- Page {c['metadata']['page_number']}: {c['text']}" for c in chunks_doc1])
        doc2_context = "\n".join([f"- Page {c['metadata']['page_number']}: {c['text']}" for c in chunks_doc2])

        prompt = f"""
You are an expert policy compliance auditor. Your job is to analyze statements from two different documents regarding a specific topic and determine if they contradict or conflict with each other.

Topic: "{topic}"

---
Document 1: {doc_id1}
Relevant Passages:
{doc1_context if doc1_context else "No relevant passages found."}

---
Document 2: {doc_id2}
Relevant Passages:
{doc2_context if doc2_context else "No relevant passages found."}

---
Instructions:
1. Determine if there is a conflict or contradiction between the policies described in Document 1 and Document 2 concerning the topic.
2. In the "reasoning", explain step-by-step how they are related. If they conflict, describe the discrepancy. If they are aligned, explain how they complement each other. If one covers it and the other doesn't mention it, explain that clearly.
3. In the list of supporting quotes, extract the relevant sentences from each document that support your conclusion.
"""

        system_instruction = "You are a precise, objective compliance auditor. Your analysis must be entirely grounded in the provided policy texts."

        try:
            analysis: ContradictionSchema = self.client.generate_structured(
                prompt=prompt,
                response_schema=ContradictionSchema,
                system_instruction=system_instruction,
                temperature=0.0
            )

            return {
                "has_conflict": analysis.has_conflict,
                "conflict_summary": analysis.conflict_summary,
                "reasoning": analysis.reasoning,
                "doc1_supporting_quotes": analysis.doc1_supporting_quotes,
                "doc2_supporting_quotes": analysis.doc2_supporting_quotes
            }
        except Exception as e:
            print(f"Error during contradiction check: {e}")
            return {
                "has_conflict": False,
                "conflict_summary": "An error occurred during contradiction analysis.",
                "reasoning": str(e),
                "doc1_supporting_quotes": [],
                "doc2_supporting_quotes": []
            }

# Quick verification if run directly
if __name__ == "__main__":
    engine = RAGEngine()
    
    # Test ask
    print("Testing ask...")
    response = engine.ask("What is the casual leave policy?")
    print(f"Answer: {response['answer']}")
    print(f"Confidence: {response['confidence']}")
    print(f"Citations: {response['citations']}")
    
    # Test contradict
    print("\nTesting contradiction check...")
    contra_res = engine.contradict(
        doc_id1="Leave Policy.pdf",
        doc_id2="Employee Handbook.pdf",
        topic="annual leave entitlement"
    )
    print(f"Has Conflict: {contra_res['has_conflict']}")
    print(f"Summary: {contra_res['conflict_summary']}")
    print(f"Reasoning: {contra_res['reasoning']}")
