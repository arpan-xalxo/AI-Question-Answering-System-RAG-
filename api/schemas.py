# api/schemas.py
from pydantic import BaseModel, Field
from typing import List, Optional


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, description="The question to ask")
    top_k: Optional[int] = Field(None, ge=1, le=20, description="Number of chunks to retrieve")


class ChunkResult(BaseModel):
    chunk_id: int
    text: str
    source: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    retrieved_chunks: List[ChunkResult]


class IngestResponse(BaseModel):
    filename: str
    num_pages: int
    num_chunks: int
    total_vectors: int
    message: str


class HealthResponse(BaseModel):
    status: str
    total_vectors: int