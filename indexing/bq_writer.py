"""
Write chunks + embeddings to BigQuery.
Table: ai-ml-labs.rag_knowledge_base.document_chunks
"""

import json
import logging
from datetime import datetime, timezone
from typing import Any

from google.cloud import bigquery

logger = logging.getLogger(__name__)

PROJECT  = "ai-ml-labs"
DATASET  = "rag_knowledge_base"
TABLE    = "document_chunks"
TABLE_ID = f"{PROJECT}.{DATASET}.{TABLE}"


def get_client() -> bigquery.Client:
    return bigquery.Client(project=PROJECT)


def write_chunks(rows: list[dict[str, Any]], client: bigquery.Client | None = None) -> None:
    """
    Each row must contain:
      chunk_id, doc_id, source, page, text, embedding (list[float]), indexed_at
    """
    client = client or get_client()
    errors = client.insert_rows_json(TABLE_ID, rows)
    if errors:
        logger.error("BigQuery insert errors: %s", errors)
        raise RuntimeError(f"BigQuery write failed: {errors}")
    logger.info("Wrote %d chunks to %s", len(rows), TABLE_ID)


def build_row(chunk, embedding: list[float]) -> dict[str, Any]:
    return {
        "chunk_id":   chunk.chunk_id,
        "doc_id":     chunk.doc_id,
        "source":     chunk.source,
        "page":       chunk.page,
        "text":       chunk.text,
        "embedding":  embedding,
        "indexed_at": datetime.now(tz=timezone.utc).isoformat(),
    }
