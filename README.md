# OpenSearch Search Quality Benchmark

A config-driven benchmark tool for comparing search quality across different OpenSearch indexes and pipelines. Measures NDCG, MRR, Recall, Precision, and latency — then generates an HTML report with charts.

## What It Does

You point it at your OpenSearch cluster, tell it which indexes/pipelines to compare, give it queries with known relevant documents, and it tells you which approach performs best.

This repo also includes setup tutorials for three multimodal document search approaches you can benchmark:

| Approach | Tutorial | Description |
|----------|----------|-------------|
| ColPali Late Interaction | [tutorials/colpali_sagemaker_setup.md](tutorials/colpali_sagemaker_setup.md) | Vision-language model on SageMaker GPU, two-stage KNN + late interaction reranking |
| BDA + Titan Modality | [tutorials/bda_titan_modality_setup.md](tutorials/bda_titan_modality_setup.md) | BDA parses elements by type, Titan embeds text and images separately |
| Text-Only Chunking | [tutorials/text_chunking_setup.md](tutorials/text_chunking_setup.md) | BDA extracts text, chunks with overlap, Titan text embedding |
| OpenSearch Cluster | [tutorials/opensearch_setup.md](tutorials/opensearch_setup.md) | Local 2-node cluster with Docker Compose |

Follow the tutorials to set up one or more approaches, ingest your data, then run the benchmark to compare them.

## Prerequisites

- Python 3.8+
- An OpenSearch cluster with your data already indexed
- Search pipelines configured (neural search, hybrid, BM25, etc.)
- A set of evaluation queries with ground-truth relevant document IDs

## Quick Start

1. Clone the repo:

```bash
git clone https://github.com/natel926/opensearch-search-benchmark.git
cd opensearch-search-benchmark
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Edit `benchmark_config.yaml`:

```yaml
opensearch:
  url: "https://localhost:9200"
  username: "admin"
  password: "admin"
  verify_ssl: false

approaches:
  - name: "My Neural Search"
    index: "my_index"
    pipeline: "my_neural_pipeline"

  - name: "My BM25 Baseline"
    index: "my_index"
    pipeline: ""   # no pipeline = default BM25

queries:
  mode: "file"
  file_path: "my_queries.csv"
  file_format: "csv"
```

4. Prepare your queries file (`my_queries.csv`):

```csv
query,relevant_doc_id
"What is the return policy?",doc_42
"How do I reset my password?",doc_15
```

For multiple relevant documents per query, separate with semicolons:

```csv
query,relevant_doc_id
"shipping options",doc_10;doc_11;doc_12
```

5. Run the benchmark:

```bash
python benchmark.py
```

6. View results in `benchmark_results/` — includes a JSON summary and an HTML report with charts.

## Command Line Options

```bash
python benchmark.py                          # uses benchmark_config.yaml
python benchmark.py --config my_config.yaml  # custom config file
python benchmark.py --max-queries 20         # quick test with 20 queries
python benchmark.py --runs 3                 # average over 3 runs for stability
```

## Configuration Reference

### `opensearch`

| Field | Description |
|---|---|
| `url` | OpenSearch cluster URL |
| `username` | Cluster username |
| `password` | Cluster password |
| `verify_ssl` | Set `false` for self-signed certs |

### `approaches`

A list of approaches to compare. Each approach needs:

| Field | Description |
|---|---|
| `name` | Display name for this approach |
| `index` | OpenSearch index name |
| `pipeline` | Search pipeline name (leave empty for default search) |

### `queries`

Two modes for loading evaluation queries:

**File mode** (recommended):

| Field | Description |
|---|---|
| `mode` | `"file"` |
| `file_path` | Path to CSV or JSON file |
| `file_format` | `"csv"` or `"json"` |

CSV format: columns `query` and `relevant_doc_id`

JSON format:
```json
[
  {"query": "my question", "relevant_docs": ["doc_1", "doc_2"]},
  {"query": "another question", "relevant_docs": ["doc_5"]}
]
```

**HuggingFace dataset mode** (requires `pip install datasets`):

| Field | Description |
|---|---|
| `mode` | `"dataset"` |
| `dataset_name` | HuggingFace dataset name |
| `dataset_split` | Dataset split (e.g., `"test"`) |
| `query_field` | Column name containing the query |
| `doc_id_template` | Template for mapping row index to doc ID (e.g., `"doc_{index_plus_1}"`) |

### `evaluation`

| Field | Description |
|---|---|
| `k_values` | List of k cutoffs for metrics (e.g., `[5, 10]`) |
| `search_size` | Number of results to retrieve per query |
| `metrics` | List of metrics: `ndcg`, `mrr`, `recall`, `precision` |

## Output

Results are saved to the `benchmark_results/` directory:

- `benchmark_summary_<timestamp>.json` — aggregated metrics per approach
- `benchmark_detail_<timestamp>.json` — per-query results for debugging
- `benchmark_report_<timestamp>.html` — standalone HTML report with Chart.js bar charts

## Metrics

| Metric | Description |
|---|---|
| NDCG@k | Normalized Discounted Cumulative Gain — how well correct results are ranked toward the top |
| MRR@k | Mean Reciprocal Rank — how quickly the first correct result appears |
| Recall@k | Percentage of relevant documents found in the top k results |
| Precision@k | Percentage of top k results that are relevant |
| Latency (ms) | Average search response time per query |
| P95 (ms) | 95th percentile latency |

## How It Works

1. Loads queries from your configured source
2. Runs warmup queries to equalize cache state
3. Executes queries in interleaved order (rotates across approaches to avoid ordering bias)
4. Computes metrics by comparing returned document IDs against ground-truth relevant documents
5. Generates summary statistics and HTML report

## License

Apache-2.0
