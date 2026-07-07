import os
import google.generativeai as genai
from dotenv import load_dotenv
from typing import List, Union

# Load env variables to get GEMINI_API_KEY
load_dotenv()

class GeminiEmbeddings:
    def __init__(self, model_name: str = "models/gemini-embedding-001"):
        self.model_name = model_name
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable is not set. Please check your .env file.")
        genai.configure(api_key=api_key)

    def embed_query(self, text: str) -> List[float]:
        """Generates embedding for a search query."""
        if not text.strip():
            # Return zero vector if text is empty (assuming 768 dimensions for text-embedding-004)
            return [0.0] * 768
            
        try:
            response = genai.embed_content(
                model=self.model_name,
                content=text,
                task_type="retrieval_query"
            )
            return response["embedding"]
        except Exception as e:
            print(f"Error generating embedding for query: {e}")
            raise

    def embed_documents(self, texts: List[str], batch_size: int = 50) -> List[List[float]]:
        """
        Generates embeddings for a list of document chunks.
        Performs batching to avoid API limits.
        """
        if not texts:
            return []

        embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            # Filter empty strings to avoid API failures
            clean_batch = [t if t.strip() else " " for t in batch]
            try:
                response = genai.embed_content(
                    model=self.model_name,
                    content=clean_batch,
                    task_type="retrieval_document"
                )
                # Google Generative AI returns a list of embeddings for list input
                embeddings.extend(response["embedding"])
            except Exception as e:
                print(f"Error generating embedding for batch starting at {i}: {e}")
                raise
                
        return embeddings

# Quick verification if run directly
if __name__ == "__main__":
    try:
        embedder = GeminiEmbeddings()
        test_q = "What is the policy for remote work?"
        emb = embedder.embed_query(test_q)
        print(f"Query embedding generated successfully! Dimension: {len(emb)}")
        
        test_docs = ["Working from home is allowed.", "Please submit your leaves in advance."]
        embs = embedder.embed_documents(test_docs)
        print(f"Doc embeddings generated successfully! Count: {len(embs)}, Dimension: {len(embs[0])}")
    except Exception as e:
        print(f"Failed verification: {e}")
