"""
FastAPI app served on Cloud Run.
POST /query  — accepts a question, returns an answer with sources.
GET  /health — health check for Cloud Run.
"""

import logging
import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from retrieval.retriever import Retriever
from retrieval.generator import Generator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PROJECT  = os.getenv("GCP_PROJECT", "ai-ml-labs")
LOCATION = os.getenv("GCP_LOCATION", "us-central1")
TOP_K    = int(os.getenv("TOP_K", "5"))

app       = FastAPI(title="RAG Chatbot API", version="1.0.0")
retriever = Retriever(project=PROJECT, location=LOCATION, top_k=TOP_K)
generator = Generator(project=PROJECT, location=LOCATION)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    top_k:    int = Field(default=5, ge=1, le=20)


class QueryResponse(BaseModel):
    answer:   str
    sources:  list[dict]
    model:    str
    chunks_used: int


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    try:
        chunks   = retriever.retrieve(request.question)
        if not chunks:
            raise HTTPException(status_code=404, detail="No relevant documents found.")

        result   = generator.generate(request.question, chunks[:request.top_k])
        return QueryResponse(
            answer      = result["answer"],
            sources     = result["sources"],
            model       = result["model"],
            chunks_used = len(chunks),
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail=str(exc))
