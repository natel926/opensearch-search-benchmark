# Approach 1: ColPali Late Interaction Reranking on SageMaker

Deploy a [ColPali](https://huggingface.co/vidore/colpali-v1.3-hf) late interaction model on Amazon SageMaker, then configure OpenSearch to use it for multimodal search with two-stage retrieval (KNN + late interaction reranking).

## Overview

ColPali treats each document page as an image and produces 1,024 patch-level embeddings (128-dim each). At search time, query tokens are compared against all document patches for fine-grained matching — similar to ColBERT, but for visual content.

```
Ingest:  Document image → SageMaker (ColPali) → 1024 patch vectors + mean-pooled vector → OpenSearch

Search:  Query text → SageMaker (ColPali) → query token vectors
                                              ↓
                                      KNN retrieval (mean-pooled, top 100)
                                              ↓
                                      Late interaction rescore (multi-vectors, top 10)
```

## Prerequisites

- AWS account with SageMaker access and an IAM execution role
- A SageMaker notebook instance (for deployment steps)
- A running OpenSearch cluster (v3.3+) with ML Commons enabled — see [opensearch_setup.md](opensearch_setup.md)

---

## Part 1: SageMaker Deployment

Run these steps in a SageMaker notebook.

### Step 1: Create the custom inference script

The default HuggingFace SageMaker container doesn't support `ColPaliForRetrieval`, so we need a custom `inference.py`:

```python
import os
os.makedirs('colpali_code', exist_ok=True)

with open('colpali_code/inference.py', 'w') as f:
    f.write('''
import torch, base64, json
from io import BytesIO
from PIL import Image
from transformers import ColPaliForRetrieval, ColPaliProcessor

def model_fn(model_dir):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ColPaliForRetrieval.from_pretrained(
        "vidore/colpali-v1.3-hf", torch_dtype=torch.float32
    ).to(device).eval()
    processor = ColPaliProcessor.from_pretrained("vidore/colpali-v1.3-hf")
    return {"model": model, "processor": processor, "device": device}

def predict_fn(data, model_dict):
    model, processor, device = model_dict["model"], model_dict["processor"], model_dict["device"]
    result = {}
    if queries := data.get("queries", []):
        inputs = processor(text=queries, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            result["query_embeddings"] = model(**inputs).embeddings.cpu().tolist()
    if images_b64 := data.get("images", []):
        pil_images = [Image.open(BytesIO(base64.b64decode(b))).convert("RGB") for b in images_b64]
        inputs = processor(images=pil_images, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            result["image_embeddings"] = model(**inputs).embeddings.cpu().tolist()
    return result

def input_fn(body, content_type):
    if content_type == "application/json": return json.loads(body)
    raise ValueError(f"Unsupported: {content_type}")

def output_fn(prediction, accept):
    return json.dumps(prediction)
'''.strip())
```

### Step 2: Package and upload to S3

```python
import subprocess, sagemaker, boto3

subprocess.run(['tar', '-czf', 'model.tar.gz', '-C', 'colpali_code', 'inference.py'], check=True)

session = sagemaker.Session()
region = session.boto_region_name
account_id = boto3.client('sts').get_caller_identity()['Account']
bucket = f'sagemaker-{region}-{account_id}'

boto3.client('s3').upload_file('model.tar.gz', bucket, 'colpali-custom/model.tar.gz')
model_data_url = f's3://{bucket}/colpali-custom/model.tar.gz'
print(f'Uploaded: {model_data_url}')
```

### Step 3: Deploy the endpoint (~5-10 min)

```python
import time
from datetime import datetime

role = sagemaker.get_execution_role()
image_uri = (
    f'763104351884.dkr.ecr.{region}.amazonaws.com/'
    'huggingface-pytorch-inference:2.6.0-transformers4.51.3-gpu-py312-cu124-ubuntu22.04'
)

sm = boto3.client('sagemaker', region_name=region)
ts = datetime.now().strftime('%Y%m%d%H%M%S')
model_name = f'colpali-custom-{ts}'
epc_name = f'colpali-custom-epc-{ts}'
ep_name = f'colpali-custom-ep-{ts}'

sm.create_model(ModelName=model_name, PrimaryContainer={
    'Image': image_uri, 'ModelDataUrl': model_data_url,
    'Environment': {'SAGEMAKER_PROGRAM': 'inference.py', 'SAGEMAKER_SUBMIT_DIRECTORY': model_data_url}
}, ExecutionRoleArn=role)

sm.create_endpoint_config(EndpointConfigName=epc_name, ProductionVariants=[{
    'VariantName': 'AllTraffic', 'ModelName': model_name,
    'InstanceType': 'ml.g4dn.xlarge', 'InitialInstanceCount': 1
}])

sm.create_endpoint(EndpointName=ep_name, EndpointConfigName=epc_name)
print(f'Creating endpoint: {ep_name}...')

while True:
    status = sm.describe_endpoint(EndpointName=ep_name)['EndpointStatus']
    print(f'  {status}')
    if status in ('InService', 'Failed'): break
    time.sleep(30)
```

### Step 4: Get values for OpenSearch

```python
creds = boto3.Session().get_credentials().get_frozen_credentials()
sm_url = f'https://runtime.sagemaker.{region}.amazonaws.com/endpoints/{ep_name}/invocations'
print(f'SageMaker URL: {sm_url}')
print(f'Region: {region}')
print(f'Access Key: {creds.access_key}')
print(f'Secret Key: {creds.secret_key}')
print(f'Session Token: {creds.token or "(none)"}')
```

---

## Part 2: OpenSearch Configuration

Run these in OpenSearch Dev Tools (`http://localhost:5601` → Dev Tools).

### Step 5: Register the model

Replace placeholders with values from Step 4.

```json
POST /_plugins/_ml/models/_register?deploy=true
{
  "name": "ColPali GPU model",
  "function_name": "remote",
  "description": "ColPali late interaction model on SageMaker GPU",
  "connector": {
    "name": "SageMaker GPU connector",
    "description": "Connector for ColPali on SageMaker",
    "version": 1,
    "protocol": "aws_sigv4",
    "parameters": { "region": "<REGION>", "service_name": "sagemaker" },
    "credential": {
      "access_key": "<ACCESS_KEY>",
      "secret_key": "<SECRET_KEY>",
      "session_token": "<SESSION_TOKEN>"
    },
    "actions": [{
      "action_type": "predict",
      "method": "POST",
      "url": "<SAGEMAKER_URL>",
      "headers": { "content-type": "application/json" },
      "request_body": "{ \"queries\": ${parameters.queries:-[]}, \"images\": ${parameters.images:-[]} }"
    }]
  }
}
```

Save the `model_id` from the response.

### Step 6: Create the index

```json
PUT /multimodal_docs
{
  "settings": { "index.knn": true, "index.knn.algo_param.ef_search": 100 },
  "mappings": {
    "properties": {
      "title": { "type": "text" },
      "description": { "type": "text" },
      "image": { "type": "binary" },
      "colbert_vectors": { "type": "object", "enabled": false },
      "knn_vector": {
        "type": "knn_vector", "dimension": 128,
        "method": { "name": "hnsw", "engine": "lucene" }
      }
    }
  }
}
```

### Step 7: Create the ingest pipeline

```json
PUT /_ingest/pipeline/colpali_pipeline
{
  "processors": [{
    "ml_inference": {
      "model_id": "<MODEL_ID>",
      "input_map": [{ "images": "$..image" }],
      "output_map": [{
        "colbert_vectors": "image_embeddings[0]",
        "knn_vector": "image_embeddings[0].meanPooling()"
      }]
    }
  }]
}
```

### Step 8: Ingest a document

```json
PUT /multimodal_docs/_doc/1?pipeline=colpali_pipeline
{
  "title": "My Document Page",
  "description": "A page from my document",
  "image": "<BASE64_ENCODED_IMAGE>"
}
```

### Step 9: Create the search pipeline

```json
PUT /_search/pipeline/colpali_search_pipeline
{
  "request_processors": [{
    "ml_inference": {
      "model_id": "<MODEL_ID>",
      "query_template": "{\n  \"query\": { \"knn\": { \"knn_vector\": { \"vector\": ${query_knn_vector}, \"k\": 100 } } },\n  \"rescore\": { \"query\": { \"rescore_query\": { \"script_score\": { \"query\": { \"match_all\": {} }, \"script\": { \"source\": \"lateInteractionScore(params.query_vector, 'colbert_vectors', params._source)\", \"params\": { \"query_vector\": ${query_colbert_vectors} } } } } } },\n  \"size\": 10,\n  \"_source\": { \"excludes\": [\"knn_vector\"] }\n}",
      "input_map": [{ "queries": "$..query.term.search_text.value" }],
      "output_map": [{
        "query_colbert_vectors": "query_embeddings[0]",
        "query_knn_vector": "query_embeddings[0].meanPooling()"
      }]
    }
  }]
}
```

### Step 10: Search

```json
GET /multimodal_docs/_search?search_pipeline=colpali_search_pipeline
{
  "query": { "term": { "search_text": { "value": "financial report" } } }
}
```

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `ConnectException` or timeout | Check SageMaker endpoint is InService |
| `403 Forbidden` | AWS credentials expired — re-register model with fresh creds |
| `lateInteractionScore` not found | Requires OpenSearch 3.3+ |
| All docs return same score | Re-ingest with real, distinct images |

## Cleanup

Delete the SageMaker endpoint when done to stop charges:

```python
sm.delete_endpoint(EndpointName=ep_name)
sm.delete_endpoint_config(EndpointConfigName=epc_name)
sm.delete_model(ModelName=model_name)
```
