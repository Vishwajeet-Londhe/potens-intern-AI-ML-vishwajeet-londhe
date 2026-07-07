import os
import chromadb
from typing import List, Dict, Any, Optional
from app.utils.pdf_parser import PDFParser
from app.utils.embeddings import GeminiEmbeddings

class VectorStoreManager:
    def __init__(self, db_path: str = "data/chroma_db", collection_name: str = "policy_documents"):
        self.db_path = db_path
        self.collection_name = collection_name
        
        # Ensure directories exist
        os.makedirs(db_path, exist_ok=True)
        
        # Initialize Chroma DB client and embeddings
        self.client = chromadb.PersistentClient(path=self.db_path)
        self.embedder = GeminiEmbeddings()
        self.parser = PDFParser()
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}  # Use cosine similarity
        )

    def ingest_directory(self, documents_dir: str) -> Dict[str, Any]:
        """
        Parses all PDF documents in the specified directory and indexes them.
        Returns a summary of the ingestion.
        """
        if not os.path.exists(documents_dir):
            raise FileNotFoundError(f"Documents directory not found at {documents_dir}")

        pdf_files = [f for f in os.listdir(documents_dir) if f.endswith(".pdf")]
        if not pdf_files:
            return {"status": "success", "message": "No PDFs found to ingest.", "chunks_added": 0}

        total_chunks = 0
        all_chunks = []
        
        for file in pdf_files:
            pdf_path = os.path.join(documents_dir, file)
            print(f"Parsing document: {file}...")
            chunks = self.parser.parse_pdf(pdf_path)
            all_chunks.extend(chunks)
            print(f"Extracted {len(chunks)} chunks from {file}")

        if not all_chunks:
            return {"status": "success", "message": "No text chunks could be extracted.", "chunks_added": 0}

        # Prepare vectors
        print(f"Generating embeddings for {len(all_chunks)} chunks...")
        texts = [chunk["text"] for chunk in all_chunks]
        embeddings = self.embedder.embed_documents(texts)

        # Ingest in Chroma in batches
        ids = [chunk["id"] for chunk in all_chunks]
        metadatas = [chunk["metadata"] for chunk in all_chunks]

        print("Writing to database...")
        # ChromaDB has internal batch limits, let's batch upserts (e.g., 100 at a time)
        batch_size = 100
        for i in range(0, len(all_chunks), batch_size):
            end_idx = min(i + batch_size, len(all_chunks))
            self.collection.upsert(
                ids=ids[i:end_idx],
                embeddings=embeddings[i:end_idx],
                documents=texts[i:end_idx],
                metadatas=metadatas[i:end_idx]
            )
            total_chunks += (end_idx - i)

        print(f"Ingestion completed! Added/updated {total_chunks} chunks.")
        return {
            "status": "success",
            "message": f"Successfully ingested {len(pdf_files)} documents.",
            "documents_processed": pdf_files,
            "chunks_added": total_chunks
        }

    def search(self, query_text: str, top_k: int = 10, filter_docs: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """
        Searches the collection for similar chunks.
        Supports filtering by source document names.
        """
        if not query_text.strip():
            return []

        query_vector = self.embedder.embed_query(query_text)
        
        # Prepare filter if specified
        where_filter = None
        if filter_docs:
            if len(filter_docs) == 1:
                where_filter = {"source_file": filter_docs[0]}
            elif len(filter_docs) > 1:
                where_filter = {"source_file": {"$in": filter_docs}}

        # Perform query
        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=top_k,
            where=where_filter
        )

        # Reformat Chroma results into a clean list of dictionaries
        formatted_results = []
        if results and "documents" in results and results["documents"]:
            docs = results["documents"][0]
            metas = results["metadatas"][0]
            ids = results["ids"][0]
            distances = results["distances"][0] if "distances" in results else [0.0] * len(docs)

            for idx in range(len(docs)):
                formatted_results.append({
                    "id": ids[idx],
                    "text": docs[idx],
                    "metadata": metas[idx],
                    # In cosine distance, smaller distance means higher similarity.
                    # Cosine distance = 1 - cosine_similarity.
                    "score": round(1.0 - distances[idx], 4)
                })

        return formatted_results

    def get_all_documents(self) -> List[str]:
        """Returns a list of unique document filenames registered in the vector database."""
        # Querying everything but with limit and only requesting metadata
        results = self.collection.get(include=["metadatas"])
        if not results or "metadatas" not in results or not results["metadatas"]:
            return []
            
        doc_names = set()
        for meta in results["metadatas"]:
            if meta and "source_file" in meta:
                doc_names.add(meta["source_file"])
                
        return sorted(list(doc_names))

# Quick verification if run directly
if __name__ == "__main__":
    db = VectorStoreManager()
    
    # Check if we have anything in the DB
    docs = db.get_all_documents()
    print(f"Currently indexed documents: {docs}")
    
    # If empty, run an ingestion test on the documents directory
    if not docs:
        print("DB is empty. Running ingestion...")
        ingest_res = db.ingest_directory("data/documents")
        print(ingest_res)
        docs = db.get_all_documents()
        print(f"Indexed documents after ingestion: {docs}")
        
    # Test query
    if docs:
        print("\nTesting search for 'remote work eligibility':")
        results = db.search("remote work eligibility", top_k=2)
        for r in results:
            print(f"- [{r['metadata']['source_file']} Page {r['metadata']['page_number']}] (Score: {r['score']})")
            print(f"  Snippet: {r['text'][:120]}...\n")
