"""
retriever/bq_retriever.py
Retrieves top-K relevant chunks from BigQuery using VECTOR_SEARCH().
"""

from __future__ import annotations
import logging
from dataclasses import dataclass

from google.cloud import bigquery

logger = logging.getLogger(__name__)

TABLE_ID = "ai-ml-labs.rag_knowledge_base.document_chunks"


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    source: str
    text: str
    score: float
    chunk_index: int


class BigQueryVectorRetriever:
    """
    Uses BigQuery VECTOR_SEARCH() to find the most semantically
    similar chunks to a query embedding.

    Args:
        project:   GCP project ID.
        table_id:  Fully-qualified BigQuery table.
        top_k:     Number of chunks to retrieve per query.
    """

    def __init__(
        self,
        project: str,
        table_id: str = TABLE_ID,
        top_k: int = 5,
    ):
        self.client = bigquery.Client(project=project)
        self.table_id = table_id
        self.top_k = top_k

    def retrieve(self, query_embedding: list[float]) -> list[RetrievedChunk]:
        """
        Run VECTOR_SEARCH against the chunk table.
        Returns top-K chunks ranked by cosine distance.
        """
        embedding_str = "[" + ",".join(str(v) for v in query_embedding) + "]"

        query = f"""
            SELECT
                base.chunk_id,
                base.doc_id,
                base.source,
                base.text,
                base.chunk_index,
                1 - distance AS score
            FROM
                VECTOR_SEARCH(
                    TABLE `{self.table_id}`,
                    'embedding',
                    (SELECT {embedding_str} AS embedding),
                    top_k => {self.top_k},
                    distance_type => 'COSINE'
                )
            ORDER BY score DESC
        """

        results = self.client.query(query).result()

        chunks = []
        for row in results:
            chunks.append(
                RetrievedChunk(
                    chunk_id=row.chunk_id,
                    doc_id=row.doc_id,
                    source=row.source,
                    text=row.text,
                    score=round(row.score, 4),
                    chunk_index=row.chunk_index,
                )
            )

        logger.info("Retrieved %d chunks for query", len(chunks))
        return chunks

    def retrieve_with_filter(
        self,
        query_embedding: list[float],
        source_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """
        Optional: filter retrieval to a specific source document.
        Useful for scoped Q&A (e.g. 'only search the 2024 report').
        """
        chunks = self.retrieve(query_embedding)
        if source_filter:
            chunks = [c for c in chunks if source_filter.lower() in c.source.lower()]
        return chunks
