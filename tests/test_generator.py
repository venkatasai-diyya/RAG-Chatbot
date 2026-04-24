"""Unit tests for prompt assembly in generator."""

from retrieval.retriever import RetrievedChunk
from retrieval.generator import build_prompt


def _make_chunk(i: int) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"c{i}", doc_id="doc1",
        source="report.pdf", page=i,
        text=f"Chunk {i} content.", score=0.9 - i * 0.1,
    )


def test_build_prompt_contains_query():
    chunks = [_make_chunk(1), _make_chunk(2)]
    prompt = build_prompt("What is AI?", chunks)
    assert "What is AI?" in prompt


def test_build_prompt_contains_chunk_text():
    chunks = [_make_chunk(1)]
    prompt = build_prompt("Any question?", chunks)
    assert "Chunk 1 content." in prompt


def test_build_prompt_contains_source():
    chunks = [_make_chunk(1)]
    prompt = build_prompt("?", chunks)
    assert "report.pdf" in prompt


def test_build_prompt_empty_chunks():
    prompt = build_prompt("Hello?", [])
    assert "Hello?" in prompt
