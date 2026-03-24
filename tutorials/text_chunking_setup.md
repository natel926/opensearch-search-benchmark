# Approach 3: Text-Only Chunking with BDA + Titan

The simplest approach: extract text from documents using BDA, chunk it into overlapping segments, embed each chunk with Titan text embeddings, and index as nested documents in OpenSearch.

## Overview

```
Ingest:  Document image → BDA (extract text) → chunk (~200 words, 30-word overlap)
                                                  → Titan inputText per chunk → 1024-dim vector
                                                    → stored as nested docs in OpenSearch

Search:  Query text → Titan inputText → 1024-dim vector → nested KNN search over chunks
```

This approach discards all visual information — tables become flattened text, and images/charts are ignored entirely.

## Prerequisites

- AWS account with Bedrock access (Titan Multimodal Embedding V1 + BDA enabled)
- OpenSearch cluster running — see [opensearch_setup.md](opensearch_setup.md)
- Python 3.8+ with `boto3`, `requests`
- Titan model registered in OpenSearch — see [bda_titan_modality_setup.md](bda_titan_modality_setup.md) Steps 1-2

---

## Step 1: Create the index

```json
PUT /multimodal_docs_customer
{
  "settings": { "index.knn": true, "index.knn.algo_param.ef_search": 100 },
  "mappings": {
    "properties": {
      "title": { "type": "text" },
      "image_url": { "type": "keyword" },
      "full_text": { "type": "text" },
      "chunks": {
        "type": "nested",
        "properties": {
          "raw_chunk": { "type": "text" },
          "chunk_embedding": {
            "type": "knn_vector", "dimension": 1024,
            "method": { "name": "hnsw", "engine": "lucene" }
          }
        }
      }
    }
  }
}
```

The `chunks` field must be `nested` — without it, OpenSearch flattens the arrays and a KNN match on one chunk's embedding could return a different chunk's text.

## Step 2: Create the search pipeline

```json
PUT /_search/pipeline/customer_search_pipeline
{
  "request_processors": [{
    "ml_inference": {
      "model_id": "<TITAN_MODEL_ID>",
      "query_template": "{\"query\":{\"nested\":{\"path\":\"chunks\",\"query\":{\"knn\":{\"chunks.chunk_embedding\":{\"vector\":${embedding},\"k\":10}}},\"inner_hits\":{\"_source\":[\"chunks.raw_chunk\"],\"size\":1}}},\"_source\":{\"excludes\":[\"chunks\"]},\"size\":10}",
      "input_map": [{ "inputText": "query.term.search_text.value" }],
      "output_map": [{ "embedding": "$.embedding" }]
    }
  }]
}
```

## Step 3: Ingest documents

Ingestion is done via a Python script:
1. Send document image to BDA → extract raw text
2. Chunk text into ~200-word segments with 30-word overlap
3. Embed each chunk with Titan `inputText`
4. Index as nested document in OpenSearch

Example chunking logic:

```python
def chunk_text(text, chunk_size=200, overlap=30):
    words = text.split()
    if len(words) <= chunk_size:
        return [text] if words else []
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(' '.join(words[start:end]))
        start = end - overlap
    return chunks
```

Unlike Approach 2, no JPG→PDF conversion is needed — BDA handles raw JPG images directly. It returns either `DOCUMENT` or `IMAGE` modality, and we just extract whatever text is available.

## Step 4: Search

```json
GET /multimodal_docs_customer/_search?search_pipeline=customer_search_pipeline
{
  "query": { "term": { "search_text": { "value": "What types of revenue does MMS collect?" } } }
}
```

Results include `inner_hits` showing the best-matching chunk text.

---

## When to Use This Approach

This approach works well when:
- Documents are primarily text-based (reports, articles, manuals)
- Simplicity and fast implementation are priorities
- You don't need to search for visual content (charts, diagrams, figures)

It will underperform on documents where visual elements carry important information.
