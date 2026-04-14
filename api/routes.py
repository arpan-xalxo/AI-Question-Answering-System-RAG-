# api/routes.py
import shutil
import os
from fastapi import APIRouter, UploadFile, File, HTTPException
from api.schemas import QueryRequest, QueryResponse, IngestResponse, HealthResponse
from pipeline import RAGPipeline
from config import config

router = APIRouter()

# Single shared pipeline instance (loaded once at startup)
_pipeline: RAGPipeline | None = None


def get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline()
    return _pipeline


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Check API health and index status."""
    pipeline = get_pipeline()
    return HealthResponse(
        status="ok",
        total_vectors=pipeline.store.total_vectors,
    )


@router.post("/ingest", response_model=IngestResponse)
async def ingest_document(file: UploadFile = File(...)):
    """
    Upload and ingest a PDF document.
    The document will be parsed, chunked, embedded, and stored in FAISS.
    """
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    # Save upload to disk
    os.makedirs(config.UPLOAD_DIR, exist_ok=True)
    save_path = os.path.join(config.UPLOAD_DIR, file.filename)

    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Ingest
    try:
        pipeline = get_pipeline()
        result = pipeline.ingest(save_path)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

    return IngestResponse(**result, message="Document ingested successfully.")


@router.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """
    Ask a question. Returns an LLM-generated answer grounded in your documents.
    """
    try:
        pipeline = get_pipeline()
        result = pipeline.query(request.question, top_k=request.top_k)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")

    return QueryResponse(
        answer=result["answer"],
        sources=result["sources"],
        retrieved_chunks=result["retrieved_chunks"],
    )