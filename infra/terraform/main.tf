terraform {
  required_version = ">= 1.5"
  required_providers {
    google = { source = "hashicorp/google", version = "~> 5.0" }
  }
  backend "gcs" {
    bucket = "ai-ml-labs-tf-state"
    prefix = "rag-pipeline"
  }
}

provider "google" {
  project = "ai-ml-labs"
  region  = "us-central1"
}

resource "google_bigquery_dataset" "rag" {
  dataset_id  = "rag_knowledge_base"
  location    = "us-central1"
  description = "RAG pipeline — document chunks and embeddings"
}

resource "google_bigquery_table" "chunks" {
  dataset_id          = google_bigquery_dataset.rag.dataset_id
  table_id            = "document_chunks"
  deletion_protection = true
  schema              = file("${path.module}/../../config/bq_schema.json")
}

resource "google_cloud_run_v2_service" "rag_api" {
  name     = "rag-chatbot-api"
  location = "us-central1"

  template {
    containers {
      image = "gcr.io/ai-ml-labs/rag-chatbot-api:latest"
      env {
        name  = "GCP_PROJECT"
        value = "ai-ml-labs"
      }
      env {
        name  = "GCP_LOCATION"
        value = "us-central1"
      }
      resources {
        limits = {
          cpu    = "2"
          memory = "2Gi"
        }
      }
    }
    scaling {
      min_instance_count = 0
      max_instance_count = 10
    }
  }
}

resource "google_cloud_run_v2_service_iam_member" "public" {
  project  = "ai-ml-labs"
  location = google_cloud_run_v2_service.rag_api.location
  name     = google_cloud_run_v2_service.rag_api.name
  role     = "roles/run.invoker"
  member   = "allUsers"
}
