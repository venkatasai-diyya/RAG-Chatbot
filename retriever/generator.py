"""
retriever/generator.py
Constructs the RAG prompt and calls Gemini 1.5 Pro to generate an answer.
"""

from __future__ import annotations
import logging

import vertexai
from vertexai.generative_models import GenerativeModel, GenerationConfig

from retriever.bq_retriever import RetrievedChunk

logger = logging.getLogger(__name__)

GEMINI_MODEL = "gemini-1.5-pro"

SYSTEM_PROMPT = """You are a helpful assistant that answers questions using only
the provided context documents. Always cite the source of your answer.
If the context does not contain enough information to answer the question,
say "I don't have enough information in the knowledge base to answer that."
Do not make up facts."""


def build_prompt(query: str, chunks: list[RetrievedChunk]) -> str:
    context_blocks = []
    for i, chunk in enumerate(chunks, 1):
        context_blocks.append(
            f"[Source {i}: {chunk.source} | score={chunk.score}]\n{chunk.text}"
        )
    context = "\n\n---\n\n".join(context_blocks)

    return f"""{SYSTEM_PROMPT}

## Context

{context}

## Question

{query}

## Answer
"""


class GeminiGenerator:
    """
    Calls Gemini 1.5 Pro with a RAG-constructed prompt.

    Args:
        project:     GCP project ID.
        location:    GCP region.
        temperature: Sampling temperature (0 = deterministic).
        max_tokens:  Max output tokens.
    """

    def __init__(
        self,
        project: str,
        location: str = "us-central1",
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ):
        vertexai.init(project=project, location=location)
        self.model = GenerativeModel(GEMINI_MODEL)
        self.generation_config = GenerationConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
        )

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> dict:
        """
        Generate an answer given a query and retrieved chunks.

        Returns a dict with:
          - answer:   The generated text
          - sources:  List of source filenames cited
          - chunks:   The raw retrieved chunks (for debugging / UI display)
        """
        if not chunks:
            return {
                "answer": "No relevant documents found in the knowledge base.",
                "sources": [],
                "chunks": [],
            }

        prompt = build_prompt(query, chunks)

        response = self.model.generate_content(
            prompt,
            generation_config=self.generation_config,
        )

        answer = response.text.strip()
        sources = list({c.source for c in chunks})

        return {
            "answer": answer,
            "sources": sources,
            "chunks": [
                {
                    "chunk_id": c.chunk_id,
                    "source": c.source,
                    "score": c.score,
                    "text_preview": c.text[:200] + "…" if len(c.text) > 200 else c.text,
                }
                for c in chunks
            ],
        }
