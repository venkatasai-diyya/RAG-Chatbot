"""
Vector retrieval from BigQuery.
Embeds the user query, finds top-K most similar chunks via cosine similarity.
"""

import logging
from dataclasses import dataclass

from google.cloud import bigquery

from indexing.embedder import Embedder

logger = logging.getLogger(__name__)

PROJECT  = "ai-ml-labs"
DATASET  = "rag_knowledge_base"
TABLE    = "document_chunks"


@dataclass
class RetrievedChunk:
    chunk_id:   str
    doc_id:     str
    source:     str
    page:       int
    text:       str
    score:      float


class Retriever:
    def __init__(self, project: str, location: str = "us-central1", top_k: int = 5):
        self.project   = project
        self.top_k     = top_k
        self.bq        = bigquery.Client(project=project)
        self.embedder  = Embedder(project=project, location=location)

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        """Embed query and retrieve top-K chunks using BigQuery vector search."""
        query_embedding = self.embedder.embed_single(query)
        embedding_str   = str(query_embedding)

        sql = f"""
            SELECT
                chunk_id,
                doc_id,
                source,
                page,
                text,
                ML.DISTANCE(embedding, {embedding_str}, 'COSINE') AS distance
            FROM `{self.project}.{DATASET}.{TABLE}`
            ORDER BY distance ASC
            LIMIT {self.top_k}
        """

        results = self.bq.query(sql).result()

        chunks = [
            RetrievedChunk(
                chunk_id = row.chunk_id,
                doc_id   = row.doc_id,
                source   = row.source,
                page     = row.page,
                text     = row.text,
                score    = 1 - row.distance,   # convert distance to similarity
            )
            for row in results
        ]

        logger.info("Retrieved %d chunks for query: %.60s…", len(chunks), query)
        return chunks
