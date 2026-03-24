# Approach 2: BDA Modality-Aware Embedding with Titan

Parse documents using Amazon Bedrock Data Automation (BDA) into typed elements (paragraphs, tables, figures), then embed each element with Amazon Titan Multimodal Embeddings — text via `inputText`, figures via `inputImage`. All embeddings share the same 1,024-dim vector space.

## Overview

```
Ingest:  Document → BDA parse → typed elements (PARAGRAPH, TABLE, FIGURE)
                                   ├─ text elements  → Titan inputText  → 1024-dim vector
                                   └─ figure elements → crop image → Titan inputImage → 1024-dim vector
                                 → stored as nested docs in OpenSearch

Search:  Query text → Titan inputText → 1024-dim vector → nested KNN search
```

## Prerequisites

- AWS account with Bedrock access (Titan Multimodal Embedding V1 + BDA enabled)
- OpenSearch cluster running — see [opensearch_setup.md](opensearch_setup.md)
- Python 3.8+ with `boto3`, `requests`, `Pillow`
- AWS credentials with Bedrock permissions

---

## Step 1: Allow Bedrock endpoints in OpenSearch

```json
PUT /_cluster/settings
{
  "persistent": {
    "plugins.ml_commons.trusted_connector_endpoints_regex": [
      "^https://bedrock-runtime\\..*[a-z0-9-]\\.amazonaws\\.com.*$",
      "^https://bedrock-data-automation-runtime\\..*\\.amazonaws\\.com.*$"
    ]
  }
}
```

## Step 2: Register the Titan connector and model

```json
POST /_plugins/_ml/connectors/_create
{
  "name": "Bedrock Titan Multimodal Embedding",
  "description": "Amazon Titan Multimodal Embedding V1",
  "version": 1,
  "protocol": "aws_sigv4",
  "credential": {
    "access_key": "<ACCESS_KEY>",
    "secret_key": "<SECRET_KEY>",
    "session_token": "<SESSION_TOKEN>"
  },
  "parameters": {
    "region": "<REGION>",
    "service_name": "bedrock",
    "model": "amazon.titan-embed-image-v1"
  },
  "actions": [{
    "action_type": "predict",
    "method": "POST",
    "headers": { "content-type": "application/json" },
    "url": "https://bedrock-runtime.${parameters.region}.amazonaws.com/model/${parameters.model}/invoke",
    "request_body": "{\"inputText\": \"${parameters.inputText:-null}\", \"inputImage\": \"${parameters.inputImage:-null}\"}"
  }]
}
```

Save the `connector_id`, then register the model:

```json
POST /_plugins/_ml/models/_register?deploy=true
{
  "name": "Titan Multimodal Embedding",
  "version": "1.0",
  "function_name": "remote",
  "connector_id": "<TITAN_CONNECTOR_ID>"
}
```

Save the `model_id`.

## Step 3: Create the index

```json
PUT /multimodal_docs_approach2
{
  "settings": { "index.knn": true, "index.knn.algo_param.ef_search": 100 },
  "mappings": {
    "properties": {
      "title": { "type": "text" },
      "image_url": { "type": "keyword" },
      "full_text": { "type": "text" },
      "elements": {
        "type": "nested",
        "properties": {
          "element_type": { "type": "keyword" },
          "sub_type": { "type": "keyword" },
          "content": { "type": "text" },
          "embedding": {
            "type": "knn_vector", "dimension": 1024,
            "method": { "name": "hnsw", "engine": "lucene" }
          }
        }
      }
    }
  }
}
```

## Step 4: Create the search pipeline

```json
PUT /_search/pipeline/approach2_search_pipeline
{
  "request_processors": [{
    "ml_inference": {
      "model_id": "<TITAN_MODEL_ID>",
      "query_template": "{\"query\":{\"nested\":{\"path\":\"elements\",\"query\":{\"knn\":{\"elements.embedding\":{\"vector\":${embedding},\"k\":10}}},\"inner_hits\":{\"_source\":[\"elements.content\",\"elements.element_type\"],\"size\":3}}},\"_source\":{\"excludes\":[\"elements\"]},\"size\":10}",
      "input_map": [{ "inputText": "query.term.search_text.value" }],
      "output_map": [{ "embedding": "$.embedding" }]
    }
  }]
}
```

## Step 5: Ingest documents

The ingestion requires a Python script because the pipeline involves:
1. Sending the document to BDA (with JPG→PDF conversion to get typed elements)
2. Parsing the BDA response into typed elements
3. Cropping figure bounding boxes from the original image
4. Embedding text elements via Titan `inputText` and figure elements via Titan `inputImage`
5. Indexing as nested documents

This multi-step process can't be done with OpenSearch ingest processors alone.

Example ingestion logic (pseudocode):

```python
# For each document:
pdf_bytes = convert_jpg_to_pdf(image)
bda_response = bedrock_client.invoke_data_automation(pdf_bytes)
elements = parse_bda_elements(bda_response)

indexed_elements = []
for elem in elements:
    if elem['type'] in ('TEXT', 'TABLE'):
        vector = titan_embed_text(elem['content'])
    elif elem['type'] == 'FIGURE':
        cropped_image = crop_bounding_box(original_image, elem['bbox'])
        vector = titan_embed_image(cropped_image)
    indexed_elements.append({
        'element_type': elem['type'],
        'content': elem['content'],
        'embedding': vector
    })

opensearch.index(index='multimodal_docs_approach2', body={
    'title': doc_title,
    'elements': indexed_elements
})
```

## Step 6: Search

```json
GET /multimodal_docs_approach2/_search?search_pipeline=approach2_search_pipeline
{
  "query": { "term": { "search_text": { "value": "revenue breakdown chart" } } }
}
```

Results include `inner_hits` showing which specific element matched (paragraph, table, or figure).

---

## Key Details

- BDA auto-detects modality from file format. JPG → `IMAGE` modality (flat text only). PDF → `DOCUMENT` modality with typed `elements[]`. Convert JPG to PDF first to get element types and bounding boxes.
- SigV4 signing service for BDA is `bedrock` (not `bedrock-data-automation-runtime`). The endpoint hostname uses `bedrock-data-automation-runtime`, but signing must use `bedrock`.
- Titan maps text and image embeddings into the same 1,024-dim vector space, so a text query can match against both text and image elements.
