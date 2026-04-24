"""
Answer generation using Gemini via Vertex AI.
Assembles retrieved chunks into a prompt and calls gemini-1.5-pro.
"""

import logging

import vertexai
from vertexai.generative_models import GenerativeModel, GenerationConfig

from retrieval.retriever import RetrievedChunk

logger = logging.getLogger(__name__)

MODEL_NAME = "gemini-1.5-pro"

SYSTEM_PROMPT = """You are a helpful assistant that answers questions based strictly on the
provided context. If the answer is not in the context, say "I don't have enough information
to answer that." Do not make up information. Cite the source document and page number when
you can."""


def build_prompt(query: str, chunks: list[RetrievedChunk]) -> str:
    context_blocks = []
    for i, chunk in enumerate(chunks, 1):
        context_blocks.append(
            f"[Source {i}: {chunk.source}, page {chunk.page}]\n{chunk.text}"
        )
    context = "\n\n---\n\n".join(context_blocks)

    return f"""{SYSTEM_PROMPT}

## Context

{context}

## Question

{query}

## Answer
"""


class Generator:
    def __init__(self, project: str, location: str = "us-central1"):
        vertexai.init(project=project, location=location)
        self.model = GenerativeModel(MODEL_NAME)
        self.config = GenerationConfig(
            temperature=0.2,
            max_output_tokens=1024,
            top_p=0.95,
        )

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> dict:
        prompt   = build_prompt(query, chunks)
        response = self.model.generate_content(prompt, generation_config=self.config)
        answer   = response.text.strip()

        sources = [
            {"source": c.source, "page": c.page, "score": round(c.score, 4)}
            for c in chunks
        ]

        logger.info("Generated answer (%d chars) from %d chunks", len(answer), len(chunks))
        return {
            "answer":  answer,
            "sources": sources,
            "model":   MODEL_NAME,
        }
