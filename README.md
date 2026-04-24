# RAG Chatbot — Vertex AI + BigQuery Vector Search

**Documents → Vertex AI Embeddings → BigQuery → Gemini → Cloud Run API**  
A production-grade Retrieval-Augmented Generation (RAG) pipeline on GCP. Index your documents once, then ask questions via a REST API — Gemini answers using only your knowledge base, with source citations.

---

## Architecture

```
INDEXING (offline)
Documents (PDF/HTML/txt)
  → Chunker (512 tokens, 64 overlap)
  → Vertex AI text-embedding-005
  → BigQuery: rag_knowledge_base.document_chunks
        (chunk_id, text, embedding FLOAT64[], source, page)

QUERY (online, per request)
User question
  → Vertex AI text-embedding-005  (embed query)
  → BigQuery ML.DISTANCE()        (top-K cosine retrieval)
  → Prompt assembly               (system + chunks + question)
  → Vertex AI gemini-1.5-pro      (generate answer)
  → Cloud Run REST API            (return answer + sources)
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Embedding model | Vertex AI `text-embedding-005` (768-dim) |
| Vector store | BigQuery `ML.DISTANCE()` cosine similarity |
| LLM | Vertex AI `gemini-1.5-pro` |
| API serving | FastAPI on Cloud Run |
| Infrastructure | Terraform |
| Language | Python 3.11 |

---

## Repository Structure

```
rag-vertex-bigquery/
├── indexing/
│   ├── chunker.py          # Load PDF/HTML/txt, split into overlapping chunks
│   ├── embedder.py         # Vertex AI embedding client with batching + retry
│   ├── bq_writer.py        # Write chunks + embeddings to BigQuery
│   └── pipeline.py         # Indexing entry point — run this to build knowledge base
├── retrieval/
│   ├── retriever.py        # Embed query, run BigQuery vector search, return top-K
│   └── generator.py        # Assemble prompt, call Gemini, return answer + sources
├── api/
│   └── main.py             # FastAPI app — POST /query, GET /health
├── tests/
│   ├── test_chunker.py
│   └── test_generator.py
├── config/
│   └── bq_schema.json      # BigQuery table schema (with FLOAT64 REPEATED embedding)
├── infra/terraform/
│   └── main.tf             # BigQuery dataset/table + Cloud Run service + IAM
├── scripts/
│   ├── index_documents.sh  # Run indexing pipeline
│   └── test_query.sh       # curl test against deployed API
├── Dockerfile
├── requirements.txt
└── .github/workflows/ci.yml
```

---

## Quickstart

### Prerequisites

- GCP project: `ai-ml-labs` with Vertex AI and BigQuery APIs enabled
- `gcloud` CLI authenticated (`gcloud auth application-default login`)
- Python 3.11, Terraform ≥ 1.5, Docker

### 1. Clone and install

```bash
git clone https://github.com/YOUR_USERNAME/rag-vertex-bigquery.git
cd rag-vertex-bigquery
pip install -r requirements.txt
```

### 2. Provision infrastructure

```bash
cd infra/terraform
terraform init
terraform apply
```

Creates: BigQuery dataset `rag_knowledge_base` + table `document_chunks`, Cloud Run service `rag-chatbot-api`.

### 3. Run tests

```bash
pytest tests/ -v --cov=indexing --cov=retrieval
```

### 4. Index your documents

Put your PDFs, HTML files, or text files into a `docs/` folder, then:

```bash
./scripts/index_documents.sh ./docs
```

Or run directly:

```bash
python -m indexing.pipeline \
  --project ai-ml-labs \
  --docs_dir ./docs \
  --location us-central1
```

Verify in BigQuery:
```sql
SELECT COUNT(*), MIN(indexed_at), MAX(indexed_at)
FROM `ai-ml-labs.rag_knowledge_base.document_chunks`;
```

### 5. Run the API locally

```bash
uvicorn api.main:app --reload --port 8080
```

Test it:
```bash
curl -X POST http://localhost:8080/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the refund policy?", "top_k": 5}'
```

Response:
```json
{
  "answer": "Based on the documents, the refund policy states...",
  "sources": [
    {"source": "policy.pdf", "page": 3, "score": 0.9241},
    {"source": "faq.txt",    "page": 0, "score": 0.8876}
  ],
  "model": "gemini-1.5-pro",
  "chunks_used": 5
}
```

### 6. Deploy to Cloud Run

```bash
# Build and push image
gcloud builds submit --tag gcr.io/ai-ml-labs/rag-chatbot-api:latest

# Deploy
gcloud run deploy rag-chatbot-api \
  --image gcr.io/ai-ml-labs/rag-chatbot-api:latest \
  --region us-central1 \
  --allow-unauthenticated \
  --set-env-vars GCP_PROJECT=ai-ml-labs,GCP_LOCATION=us-central1

# Test deployed endpoint
export API_ENDPOINT=$(gcloud run services describe rag-chatbot-api \
  --region us-central1 --format "value(status.url)")
./scripts/test_query.sh "Summarise the key findings"
```

---

## BigQuery Schema

| Column | Type | Notes |
|---|---|---|
| `chunk_id` | STRING | Unique per chunk — `{doc_id}_p{page}_c{n}` |
| `doc_id` | STRING | Source document identifier |
| `source` | STRING | File path or GCS URI |
| `page` | INTEGER | PDF page number (0 for non-PDF) |
| `text` | STRING | Raw chunk text (≈ 512 tokens) |
| `embedding` | FLOAT64 REPEATED | 768-dimensional vector from `text-embedding-005` |
| `indexed_at` | TIMESTAMP | UTC time of indexing |

Vector search query used at runtime:
```sql
SELECT chunk_id, text, source, page,
       ML.DISTANCE(embedding, @query_vector, 'COSINE') AS distance
FROM `ai-ml-labs.rag_knowledge_base.document_chunks`
ORDER BY distance ASC
LIMIT 5
```

---

## Extending

- **Add re-ranking** — after retrieval, use a cross-encoder to re-rank chunks before passing to Gemini.
- **Add chat history** — extend `QueryRequest` with a `history` field and include prior turns in the prompt.
- **Hybrid search** — combine vector similarity with BM25 keyword search in BigQuery for better recall on exact terms.
- **Streaming responses** — switch to `model.generate_content(..., stream=True)` and use FastAPI `StreamingResponse`.
- **Multi-tenant** — add a `tenant_id` column to `document_chunks` and filter by it in retrieval.

---

## License

MIT
