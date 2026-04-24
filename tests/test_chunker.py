"""Unit tests for the document chunker."""

import pytest
from indexing.chunker import _split_text, Chunk


def test_split_text_basic():
    text   = "word " * 600
    chunks = _split_text(text, chunk_size=100, overlap=10)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) <= 100 * 4 + 50


def test_split_text_short_doc():
    text   = "This is a short document."
    chunks = _split_text(text, chunk_size=512, overlap=64)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_split_text_overlap():
    text   = "a" * 2000
    chunks = _split_text(text, chunk_size=100, overlap=20)
    assert len(chunks) >= 2


def test_chunk_dataclass():
    chunk = Chunk(
        doc_id="doc1", chunk_id="doc1_c0",
        text="Hello world", source="test.txt"
    )
    assert chunk.doc_id   == "doc1"
    assert chunk.page     == 0
    assert chunk.metadata == {}
