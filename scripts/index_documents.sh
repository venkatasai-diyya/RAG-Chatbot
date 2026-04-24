#!/bin/bash
# Run the indexing pipeline against a local docs/ folder
# Usage: ./scripts/index_documents.sh

set -e

PROJECT="ai-ml-labs"
DOCS_DIR="${1:-./docs}"
LOCATION="us-central1"

echo "Indexing documents from: $DOCS_DIR"
python -m indexing.pipeline \
  --project "$PROJECT" \
  --docs_dir "$DOCS_DIR" \
  --location "$LOCATION"

echo "Done. Check BigQuery: ai-ml-labs.rag_knowledge_base.document_chunks"
