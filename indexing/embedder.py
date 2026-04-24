"""
Vertex AI embedding client.
Batches chunks and returns embedding vectors using text-embedding-005.
"""

import logging
import time
from typing import Any

from google.cloud import aiplatform
from vertexai.language_models import TextEmbeddingModel

logger = logging.getLogger(__name__)

MODEL_NAME  = "text-embedding-005"
BATCH_SIZE  = 5      # Vertex AI embedding batch limit
RETRY_DELAY = 2.0    # seconds between retries


class Embedder:
    def __init__(self, project: str, location: str = "us-central1"):
        aiplatform.init(project=project, location=location)
        self.model = TextEmbeddingModel.from_pretrained(MODEL_NAME)

    def embed_texts(self, texts: list[str], retries: int = 3) -> list[list[float]]:
        """Embed a list of texts, batching automatically."""
        all_embeddings: list[list[float]] = []

        for i in range(0, len(texts), BATCH_SIZE):
            batch = texts[i : i + BATCH_SIZE]
            for attempt in range(retries):
                try:
                    results = self.model.get_embeddings(batch)
                    all_embeddings.extend([r.values for r in results])
                    break
                except Exception as exc:
                    logger.warning("Embed attempt %d failed: %s", attempt + 1, exc)
                    if attempt < retries - 1:
                        time.sleep(RETRY_DELAY * (attempt + 1))
                    else:
                        raise

        logger.info("Embedded %d texts in %d batches", len(texts), len(texts) // BATCH_SIZE + 1)
        return all_embeddings

    def embed_single(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]
