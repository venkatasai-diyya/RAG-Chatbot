#!/bin/bash
# Test the deployed API endpoint
# Usage: ./scripts/test_query.sh "Your question here"

ENDPOINT="${API_ENDPOINT:-http://localhost:8080}"
QUESTION="${1:-What is the main topic of the documents?}"

curl -s -X POST "$ENDPOINT/query" \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"$QUESTION\", \"top_k\": 5}" | python3 -m json.tool
