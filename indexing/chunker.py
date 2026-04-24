"""
Document loading and chunking for the RAG indexing pipeline.
Supports PDF, HTML, and plain text files.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

logger = logging.getLogger(__name__)

CHUNK_SIZE    = 512   # approx tokens (1 token ≈ 4 chars)
CHUNK_OVERLAP = 64


@dataclass
class Chunk:
    doc_id:   str
    chunk_id: str
    text:     str
    source:   str
    page:     int = 0
    metadata: dict = field(default_factory=dict)


def _split_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    char_size    = chunk_size * 4
    char_overlap = overlap * 4
    chunks, start = [], 0
    while start < len(text):
        chunk = text[start : start + char_size].strip()
        if chunk:
            chunks.append(chunk)
        start += char_size - char_overlap
    return chunks


def _load_pdf(path: str) -> list[tuple[int, str]]:
    try:
        import pypdf
        reader = pypdf.PdfReader(path)
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    except ImportError:
        raise ImportError("pip install pypdf")


def _load_html(path: str) -> str:
    try:
        from bs4 import BeautifulSoup
        html = Path(path).read_text(encoding="utf-8")
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        return soup.get_text(separator=" ", strip=True)
    except ImportError:
        raise ImportError("pip install beautifulsoup4")


def chunk_document(doc_id: str, source: str) -> Iterator[Chunk]:
    ext = Path(source).suffix.lower()
    if ext == ".pdf":
        for page_num, page_text in _load_pdf(source):
            for i, text in enumerate(_split_text(page_text)):
                yield Chunk(doc_id=doc_id, chunk_id=f"{doc_id}_p{page_num}_c{i}",
                            text=text, source=source, page=page_num)
    elif ext in (".html", ".htm"):
        for i, text in enumerate(_split_text(_load_html(source))):
            yield Chunk(doc_id=doc_id, chunk_id=f"{doc_id}_c{i}", text=text, source=source)
    else:
        raw = Path(source).read_text(encoding="utf-8")
        for i, text in enumerate(_split_text(raw)):
            yield Chunk(doc_id=doc_id, chunk_id=f"{doc_id}_c{i}", text=text, source=source)
    logger.info("Chunked %s", doc_id)
