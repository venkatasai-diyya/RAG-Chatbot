"""
Indexing pipeline entry point.
Usage:
    python -m indexing.pipeline \
        --project ai-ml-labs \
        --docs_dir ./docs \
        --location us-central1
"""

import argparse
import logging
from pathlib import Path

from indexing.chunker import chunk_document
from indexing.embedder import Embedder
from indexing.bq_writer import build_row, write_chunks, get_client

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".html", ".htm", ".txt", ".md"}
BATCH_WRITE_SIZE = 50


def run(project: str, docs_dir: str, location: str = "us-central1") -> None:
    embedder  = Embedder(project=project, location=location)
    bq_client = get_client()
    doc_paths = [
        p for p in Path(docs_dir).rglob("*")
        if p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    if not doc_paths:
        logger.warning("No supported documents found in %s", docs_dir)
        return

    logger.info("Found %d documents to index", len(doc_paths))
    batch: list[dict] = []

    for doc_path in doc_paths:
        doc_id = doc_path.stem
        logger.info("Processing: %s", doc_path)

        chunks = list(chunk_document(doc_id=doc_id, source=str(doc_path)))
        if not chunks:
            continue

        texts      = [c.text for c in chunks]
        embeddings = embedder.embed_texts(texts)

        for chunk, embedding in zip(chunks, embeddings):
            batch.append(build_row(chunk, embedding))

            if len(batch) >= BATCH_WRITE_SIZE:
                write_chunks(batch, bq_client)
                batch = []

    if batch:
        write_chunks(batch, bq_client)

    logger.info("Indexing complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project",  required=True)
    parser.add_argument("--docs_dir", required=True)
    parser.add_argument("--location", default="us-central1")
    args = parser.parse_args()
    run(args.project, args.docs_dir, args.location)
