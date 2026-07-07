from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import os

from app.rag.engine import RAGEngine

app = FastAPI(
    title="Potens RAG Policy Q&A API",
    description="API for questioning employee policies with citations and detecting policy contradictions.",
    version="1.0.0"
)

# Enable CORS for frontend clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global engine instance
# Initialized lazily or at module load
engine = RAGEngine()

# API Request Models
class AskRequest(BaseModel):
    query: str = Field(..., description="The query to ask the RAG system.")
    top_k_retrieval: int = Field(10, description="Number of chunks to retrieve in the first stage.")
    top_k_rerank: int = Field(3, description="Number of chunks to keep after LLM reranking.")

class ContradictRequest(BaseModel):
    doc_id1: str = Field(..., description="Filename of the first document (e.g. 'Leave Policy.pdf').")
    doc_id2: str = Field(..., description="Filename of the second document (e.g. 'Employee Handbook.pdf').")
    topic: str = Field(..., description="The topic to analyze for contradictions/conflicts.")

# API Response Models
class CitationResponse(BaseModel):
    source_file: str
    page_number: int
    snippet: str

class ChunkResponse(BaseModel):
    text: str
    source_file: str
    page_number: int
    rerank_score: float
    rerank_reasoning: str

class AskResponse(BaseModel):
    answer: str
    confidence: float
    citations: List[CitationResponse]
    requires_human_verification: bool
    retrieved_chunks: List[ChunkResponse]

class ContradictResponse(BaseModel):
    has_conflict: bool
    conflict_summary: str
    reasoning: str
    doc1_supporting_quotes: List[str]
    doc2_supporting_quotes: List[str]

class IngestResponse(BaseModel):
    status: str
    message: str
    documents_processed: List[str]
    chunks_added: int


@app.get("/")
def read_root():
    return {
        "message": "Welcome to the Potens RAG API",
        "docs_url": "/docs",
        "status": "active"
    }

@app.post("/ask", response_model=AskResponse)
def ask_question(request: AskRequest):
    """
    Query the RAG engine over indexed policy documents.
    Returns the answer, citations, confidence score, and raw retrieved chunks.
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    
    try:
        response = engine.ask(
            query=request.query,
            top_k_retrieval=request.top_k_retrieval,
            top_k_rerank=request.top_k_rerank
        )
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG Engine ask failure: {str(e)}")


@app.post("/contradict", response_model=ContradictResponse)
def check_contradiction(request: ContradictRequest):
    """
    Compare two documents on a topic to identify policy conflicts or differences.
    """
    if not request.topic.strip():
        raise HTTPException(status_code=400, detail="Topic cannot be empty.")
    
    available_docs = engine.db.get_all_documents()
    if not available_docs:
        raise HTTPException(status_code=400, detail="No documents are currently indexed in the system.")
        
    if request.doc_id1 not in available_docs:
        raise HTTPException(status_code=404, detail=f"Document '{request.doc_id1}' not found in index. Available: {available_docs}")
    if request.doc_id2 not in available_docs:
        raise HTTPException(status_code=404, detail=f"Document '{request.doc_id2}' not found in index. Available: {available_docs}")

    try:
        response = engine.contradict(
            doc_id1=request.doc_id1,
            doc_id2=request.doc_id2,
            topic=request.topic
        )
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Contradiction check failure: {str(e)}")


@app.get("/documents", response_model=List[str])
def list_documents():
    """
    List all documents currently registered and indexed in the vector store.
    """
    try:
        return engine.db.get_all_documents()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch documents: {str(e)}")


@app.post("/ingest", response_model=IngestResponse)
def trigger_ingestion():
    """
    Scans the 'data/documents' directory and indexes all PDF files.
    """
    try:
        doc_dir = os.path.join("data", "documents")
        result = engine.db.ingest_directory(doc_dir)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.api.main:app", host="127.0.0.1", port=8000, reload=True)
