"""
Reusable Search Quality Benchmark Framework
============================================
Compares search approaches on OpenSearch by running queries with known
relevant documents and computing NDCG, MRR, Recall, Precision, and latency.

Controlled variables:
- Same queries run against all approaches in interleaved order
- Warmup queries run first to equalize cache state
- Multiple runs averaged to reduce variance
- Environment info recorded in output for reproducibility

Config-driven: edit benchmark_config.yaml to change approaches, dataset, metrics.

Usage:
  python3 benchmark.py                          # uses benchmark_config.yaml
  python3 benchmark.py --config my_config.yaml  # custom config
  python3 benchmark.py --max-queries 20         # quick test with 20 queries
  python3 benchmark.py --runs 3                 # average over 3 runs
"""
import argparse
import json
import math
import os
import time
from datetime import datetime

import requests
import urllib3
import yaml

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


# ---------------------------------------------------------------------------
# Metric calculations
# ---------------------------------------------------------------------------

def dcg_at_k(relevances, k):
    """Discounted Cumulative Gain at k."""
    relevances = relevances[:k]
    return sum(rel / math.log2(i + 2) for i, rel in enumerate(relevances))


def ndcg_at_k(relevances, k):
    """Normalized DCG at k. Relevances is a list of 0/1 for each result."""
    actual = dcg_at_k(relevances, k)
    ideal = dcg_at_k(sorted(relevances, reverse=True), k)
    return actual / ideal if ideal > 0 else 0.0


def mrr_at_k(relevances, k):
    """Mean Reciprocal Rank at k."""
    for i, rel in enumerate(relevances[:k]):
        if rel > 0:
            return 1.0 / (i + 1)
    return 0.0


def recall_at_k(relevances, k, total_relevant=1):
    """Recall at k."""
    found = sum(1 for r in relevances[:k] if r > 0)
    return found / total_relevant if total_relevant > 0 else 0.0


def precision_at_k(relevances, k):
    """Precision at k."""
    relevant = sum(1 for r in relevances[:k] if r > 0)
    return relevant / k if k > 0 else 0.0


# ---------------------------------------------------------------------------
# Query loading
# ---------------------------------------------------------------------------

def load_queries_from_dataset(config):
    """Load queries from a HuggingFace dataset."""
    from datasets import load_dataset

    qcfg = config["queries"]
    ds = load_dataset(qcfg["dataset_name"], split=qcfg["dataset_split"])

    queries = []
    for i, row in enumerate(ds):
        query = row.get(qcfg["query_field"])
        if not query or str(query).strip().lower() in ("", "none"):
            continue

        doc_id = qcfg["doc_id_template"].replace("{index_plus_1}", str(i + 1))
        queries.append({
            "query": str(query).strip(),
            "relevant_docs": [doc_id],
            "row_index": i,
        })

    return queries


def load_queries_from_file(config):
    """Load queries from a local CSV or JSON file."""
    qcfg = config["queries"]
    path = qcfg["file_path"]
    fmt = qcfg.get("file_format", "csv")

    queries = []
    if fmt == "csv":
        import csv
        with open(path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                q = row.get("query", "").strip()
                doc_id = row.get("relevant_doc_id", "").strip()
                if q and doc_id:
                    queries.append({
                        "query": q,
                        "relevant_docs": [d.strip() for d in doc_id.split(";")],
                    })
    elif fmt == "json":
        with open(path) as f:
            data = json.load(f)
        for item in data:
            q = item.get("query", "").strip()
            docs = item.get("relevant_docs", [])
            if isinstance(docs, str):
                docs = [docs]
            if q and docs:
                queries.append({"query": q, "relevant_docs": docs})

    return queries


def load_queries(config):
    """Load queries based on config mode."""
    mode = config["queries"]["mode"]
    if mode == "dataset":
        return load_queries_from_dataset(config)
    elif mode == "file":
        return load_queries_from_file(config)
    else:
        raise ValueError(f"Unknown query mode: {mode}")


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def search_opensearch(os_config, index, pipeline, query, size=10):
    """Run a search query against OpenSearch and return hits + timing."""
    url = f"{os_config['url']}/{index}/_search"
    params = {
        "_source_excludes": "image,colbert_vectors,knn_vector,multimodal_embedding,"
                            "elements.embedding,chunks.chunk_embedding",
    }
    if pipeline:
        params["search_pipeline"] = pipeline

    body = {"query": {"term": {"search_text": {"value": query}}}, "size": size}

    auth = (os_config["username"], os_config["password"])
    verify = os_config.get("verify_ssl", False)

    max_retries = 3
    for attempt in range(max_retries):
        start = time.time()
        resp = requests.post(
            url, params=params, auth=auth, verify=verify,
            headers={"Content-Type": "application/json"},
            json=body,
        )
        latency_ms = (time.time() - start) * 1000

        if resp.status_code == 200:
            data = resp.json()
            hits = data.get("hits", {}).get("hits", [])
            took_ms = data.get("took", 0)
            return hits, latency_ms, took_ms

        # Retry on circuit breaker errors
        if resp.status_code == 429 or "circuit_breaking_exception" in resp.text:
            wait = 2 ** attempt  # 1s, 2s, 4s
            time.sleep(wait)
            continue

        return None, latency_ms, resp.text[:200]

    return None, latency_ms, resp.text[:200]


# ---------------------------------------------------------------------------
# Environment & controlled variables
# ---------------------------------------------------------------------------

def collect_environment(os_config, approaches):
    """Record environment info for reproducibility."""
    env = {
        "timestamp": datetime.now().isoformat(),
        "opensearch_url": os_config["url"],
    }

    # Get OpenSearch version
    try:
        resp = requests.get(
            os_config["url"],
            auth=(os_config["username"], os_config["password"]),
            verify=os_config.get("verify_ssl", False),
            timeout=5,
        )
        if resp.status_code == 200:
            info = resp.json()
            env["opensearch_version"] = info.get("version", {}).get("number", "unknown")
            env["cluster_name"] = info.get("cluster_name", "unknown")
    except Exception:
        env["opensearch_version"] = "unavailable"

    # Get doc count per index
    for approach in approaches:
        index = approach["index"]
        try:
            resp = requests.get(
                f"{os_config['url']}/{index}/_count",
                auth=(os_config["username"], os_config["password"]),
                verify=os_config.get("verify_ssl", False),
                timeout=5,
            )
            if resp.status_code == 200:
                env[f"doc_count_{index}"] = resp.json().get("count", "unknown")
        except Exception:
            env[f"doc_count_{index}"] = "unavailable"

    return env


def run_warmup(os_config, approaches, queries, search_size, n_warmup=3):
    """Run warmup queries to equalize cache state across approaches."""
    warmup_queries = queries[:n_warmup] if len(queries) >= n_warmup else queries
    print(f"Running {len(warmup_queries)} warmup queries per approach...")
    for approach in approaches:
        for qinfo in warmup_queries:
            search_opensearch(
                os_config, approach["index"], approach["pipeline"],
                qinfo["query"], search_size,
            )
    print("Warmup complete.\n")


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------

def run_benchmark(config, max_queries=None, num_runs=1):
    """Run the full benchmark and return results."""
    print("=" * 60)
    print("Search Quality Benchmark")
    print("=" * 60)

    # Load queries
    print("\nLoading queries...")
    queries = load_queries(config)
    if max_queries:
        queries = queries[:max_queries]
    print(f"Loaded {len(queries)} queries with ground truth")

    os_config = config["opensearch"]
    approaches = config["approaches"]
    k_values = config["evaluation"]["k_values"]
    search_size = config["evaluation"]["search_size"]
    metrics_list = config["evaluation"]["metrics"]

    # Collect environment info
    print("\nCollecting environment info...")
    env_info = collect_environment(os_config, approaches)
    for key, val in env_info.items():
        if key.startswith("doc_count_"):
            print(f"  {key.replace('doc_count_', '')}: {val} docs")
    print(f"  OpenSearch: {env_info.get('opensearch_version', '?')}")

    # Warmup
    run_warmup(os_config, approaches, queries, search_size)

    # Run benchmark (potentially multiple runs)
    all_runs = {a["name"]: [] for a in approaches}

    for run_idx in range(num_runs):
        if num_runs > 1:
            print(f"=== Run {run_idx + 1}/{num_runs} ===")

        # Interleaved execution: for each query, run all approaches before
        # moving to the next query. This ensures fair cache/load conditions.
        run_data = {a["name"]: {"per_query": [], "latencies": [], "errors": 0}
                    for a in approaches}

        for qi, qinfo in enumerate(queries):
            query = qinfo["query"]
            relevant = set(qinfo["relevant_docs"])

            for approach in approaches:
                name = approach["name"]
                hits, latency_ms, extra = search_opensearch(
                    os_config, approach["index"], approach["pipeline"],
                    query, search_size,
                )

                if hits is None:
                    run_data[name]["errors"] += 1
                    if run_data[name]["errors"] <= 3:
                        print(f"  ERROR [{name}] query {qi}: {extra}")
                    continue

                run_data[name]["latencies"].append(latency_ms)

                result_ids = [h["_id"] for h in hits]
                relevances = [1 if rid in relevant else 0 for rid in result_ids]

                qresult = {
                    "query": query,
                    "relevant_docs": list(relevant),
                    "result_ids": result_ids,
                    "relevances": relevances,
                    "latency_ms": round(latency_ms, 1),
                    "took_ms": extra if isinstance(extra, int) else 0,
                }

                for k in k_values:
                    if "ndcg" in metrics_list:
                        qresult[f"ndcg@{k}"] = round(ndcg_at_k(relevances, k), 4)
                    if "mrr" in metrics_list:
                        qresult[f"mrr@{k}"] = round(mrr_at_k(relevances, k), 4)
                    if "recall" in metrics_list:
                        qresult[f"recall@{k}"] = round(recall_at_k(relevances, k), 4)
                    if "precision" in metrics_list:
                        qresult[f"precision@{k}"] = round(precision_at_k(relevances, k), 4)

                run_data[name]["per_query"].append(qresult)

            # Progress
            if (qi + 1) % 20 == 0 or qi == len(queries) - 1:
                print(f"  Processed {qi + 1}/{len(queries)} queries...")

            # Small delay between queries to reduce memory pressure
            time.sleep(0.1)

        for name in run_data:
            all_runs[name].append(run_data[name])

    # Aggregate across runs
    results = {}
    for approach in approaches:
        name = approach["name"]
        runs = all_runs[name]

        # Use last run's per_query for detail output
        last_run = runs[-1]

        # Average metrics across runs
        agg = {"approach": name, "index": approach["index"],
               "pipeline": approach["pipeline"]}
        agg["total_queries"] = len(queries)
        agg["num_runs"] = num_runs
        agg["successful_queries"] = last_run["per_query"].__len__()
        agg["errors"] = last_run["errors"]

        for k in k_values:
            for metric in metrics_list:
                key = f"{metric}@{k}"
                # Average the mean across all runs
                run_means = []
                for run in runs:
                    values = [q[key] for q in run["per_query"] if key in q]
                    if values:
                        run_means.append(sum(values) / len(values))
                agg[f"mean_{key}"] = round(
                    sum(run_means) / len(run_means), 4) if run_means else 0

        # Latency: pool all runs together
        all_latencies = []
        for run in runs:
            all_latencies.extend(run["latencies"])
        if all_latencies:
            all_latencies.sort()
            n = len(all_latencies)
            agg["latency_mean_ms"] = round(sum(all_latencies) / n, 1)
            agg["latency_median_ms"] = round(all_latencies[n // 2], 1)
            agg["latency_p95_ms"] = round(all_latencies[int(n * 0.95)], 1)
            agg["latency_p99_ms"] = round(all_latencies[int(n * 0.99)], 1)

        results[name] = {
            "aggregate": agg,
            "per_query": last_run["per_query"],
        }

        # Print summary
        print(f"\n--- {name} ---")
        print(f"    Index: {approach['index']} | Pipeline: {approach['pipeline']}")
        print(f"    Queries: {agg['successful_queries']} ok, {agg['errors']} errors"
              + (f" | Averaged over {num_runs} runs" if num_runs > 1 else ""))
        for k in k_values:
            parts = []
            for metric in metrics_list:
                key = f"mean_{metric}@{k}"
                if key in agg:
                    parts.append(f"{metric.upper()}@{k}={agg[key]:.4f}")
            print(f"    {' | '.join(parts)}")
        if all_latencies:
            print(f"    Latency: mean={agg['latency_mean_ms']:.0f}ms, "
                  f"median={agg['latency_median_ms']:.0f}ms, "
                  f"p95={agg['latency_p95_ms']:.0f}ms")

    # Attach environment info
    results["_environment"] = env_info
    print()

    return results


def print_summary_table(results, config):
    """Print a formatted comparison table."""
    k_values = config["evaluation"]["k_values"]
    metrics_list = config["evaluation"]["metrics"]

    print("=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)

    # Build header
    cols = ["Approach"]
    for k in k_values:
        for m in metrics_list:
            cols.append(f"{m.upper()}@{k}")
    cols.extend(["Latency(ms)", "P95(ms)"])

    # Column widths
    widths = [max(35, len(cols[0]))]
    for c in cols[1:]:
        widths.append(max(12, len(c) + 2))

    # Print header
    header = ""
    for i, c in enumerate(cols):
        header += c.ljust(widths[i])
    print(header)
    print("-" * len(header))

    # Print rows
    for name, data in results.items():
        if name.startswith("_"):
            continue
        agg = data["aggregate"]
        row = name.ljust(widths[0])
        ci = 1
        for k in k_values:
            for m in metrics_list:
                val = agg.get(f"mean_{m}@{k}", 0)
                row += f"{val:.4f}".ljust(widths[ci])
                ci += 1
        row += f"{agg.get('latency_mean_ms', 0):.0f}".ljust(widths[ci])
        ci += 1
        row += f"{agg.get('latency_p95_ms', 0):.0f}".ljust(widths[ci])
        print(row)

    print()

def generate_html_report(summary, html_path):
    """Generate a standalone HTML report with Chart.js bar charts."""
    results = summary["results"]
    env = summary.get("environment", {})
    cv = summary.get("controlled_variables", {})
    cfg = summary.get("config", {})
    k_values = cfg.get("k_values", [5, 10])
    names = list(results.keys())

    # Colors for up to 6 approaches
    colors = [
        "rgba(54,162,235,0.8)", "rgba(255,159,64,0.8)", "rgba(75,192,192,0.8)",
        "rgba(153,102,255,0.8)", "rgba(255,99,132,0.8)", "rgba(255,205,86,0.8)",
    ]
    borders = [c.replace("0.8", "1") for c in colors]

    # Build metric datasets for each k
    def chart_datasets(metric, k):
        vals = [results[n].get(f"mean_{metric}@{k}", 0) for n in names]
        return vals

    # Build the charts JS
    charts_js = ""
    chart_idx = 0
    for k in k_values:
        for metric in ["ndcg", "mrr", "recall", "precision"]:
            vals = chart_datasets(metric, k)
            chart_idx += 1
            cid = f"chart{chart_idx}"
            charts_js += f"""
    new Chart(document.getElementById('{cid}'), {{
        type: 'bar',
        data: {{
            labels: {json.dumps(names)},
            datasets: [{{
                label: '{metric.upper()}@{k}',
                data: {json.dumps(vals)},
                backgroundColor: {json.dumps(colors[:len(names)])},
                borderColor: {json.dumps(borders[:len(names)])},
                borderWidth: 1
            }}]
        }},
        options: {{
            responsive: true,
            plugins: {{ title: {{ display: true, text: '{metric.upper()}@{k}' }} }},
            scales: {{ y: {{ beginAtZero: true, max: 1.0 }} }}
        }}
    }});
"""

    # Latency chart
    lat_mean = [results[n].get("latency_mean_ms", 0) for n in names]
    lat_p95 = [results[n].get("latency_p95_ms", 0) for n in names]
    chart_idx += 1
    charts_js += f"""
    new Chart(document.getElementById('chart{chart_idx}'), {{
        type: 'bar',
        data: {{
            labels: {json.dumps(names)},
            datasets: [
                {{ label: 'Mean (ms)', data: {json.dumps(lat_mean)}, backgroundColor: 'rgba(54,162,235,0.8)', borderColor: 'rgba(54,162,235,1)', borderWidth: 1 }},
                {{ label: 'P95 (ms)', data: {json.dumps(lat_p95)}, backgroundColor: 'rgba(255,99,132,0.8)', borderColor: 'rgba(255,99,132,1)', borderWidth: 1 }}
            ]
        }},
        options: {{
            responsive: true,
            plugins: {{ title: {{ display: true, text: 'Latency Comparison' }} }},
            scales: {{ y: {{ beginAtZero: true }} }}
        }}
    }});
"""

    # Build summary table rows
    table_rows = ""
    for n in names:
        r = results[n]
        cols = [n]
        for k in k_values:
            for m in ["ndcg", "mrr", "recall", "precision"]:
                v = r.get(f"mean_{m}@{k}", 0)
                cols.append(f"{v:.4f}")
        cols.append(f"{r.get('latency_mean_ms', 0):.0f}")
        cols.append(f"{r.get('latency_p95_ms', 0):.0f}")
        table_rows += "<tr>" + "".join(f"<td>{c}</td>" for c in cols) + "</tr>\n"

    # Table headers with tooltips
    tooltips = {
        "NDCG": "Normalized Discounted Cumulative Gain — measures how well the correct results are ranked toward the top. Higher is better (max 1.0).",
        "MRR": "Mean Reciprocal Rank — how quickly the first correct result appears. 1.0 means it is always the first result.",
        "Recall": "What percentage of all relevant documents were found in the top results.",
        "Precision": "What percentage of the returned results are actually relevant.",
    }
    th = "<th>Approach</th>"
    for k in k_values:
        for m in ["NDCG", "MRR", "Recall", "Precision"]:
            th += f'<th title="{tooltips[m]}">{m}@{k}</th>'
    th += '<th title="Average response time per query in milliseconds">Latency(ms)</th>'
    th += '<th title="95th percentile latency — 95% of queries were faster than this">P95(ms)</th>'

    # Canvas elements
    canvases = ""
    for i in range(1, chart_idx + 1):
        label = "Latency Comparison" if i == chart_idx else ""
        canvases += f'<div class="chart-box"><canvas id="chart{i}"></canvas></div>\n'

    # Environment info
    env_html = ""
    for ek, ev in env.items():
        env_html += f"<tr><td>{ek}</td><td>{ev}</td></tr>"

    # Controlled variables
    cv_html = ""
    for ck, cv_val in cv.items():
        cv_html += f"<tr><td>{ck}</td><td>{cv_val}</td></tr>"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Benchmark Report — {summary.get('timestamp','')}</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 20px; background: #f5f5f5; color: #333; }}
  h1 {{ color: #1a73e8; }}
  h2 {{ margin-top: 30px; border-bottom: 2px solid #1a73e8; padding-bottom: 4px; }}
  .charts {{ display: flex; flex-wrap: wrap; gap: 16px; }}
  .chart-box {{ background: #fff; border-radius: 8px; padding: 12px; box-shadow: 0 1px 3px rgba(0,0,0,0.12); width: 420px; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: 10px; background: #fff; border-radius: 8px; overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,0.12); }}
  th, td {{ padding: 8px 12px; text-align: left; border-bottom: 1px solid #eee; font-size: 13px; }}
  th {{ background: #1a73e8; color: #fff; }}
  th[title] {{ cursor: help; text-decoration: underline dotted; }}
  tr:hover {{ background: #f0f7ff; }}
  .meta {{ display: flex; gap: 24px; flex-wrap: wrap; }}
  .meta table {{ width: auto; }}
  .definitions {{ background: #fff; border-radius: 8px; padding: 16px 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.12); margin-top: 10px; }}
  .definitions dt {{ font-weight: 600; color: #1a73e8; margin-top: 10px; }}
  .definitions dd {{ margin: 2px 0 0 0; color: #555; font-size: 13px; }}
</style>
</head>
<body>
<h1>Search Quality Benchmark Report</h1>
<p>Generated: {summary.get('timestamp','')}</p>

<h2>Summary Table</h2>
<p style="font-size:12px;color:#888;">Hover over column headers for metric descriptions.</p>
<div style="overflow-x:auto;">
<table>
<tr>{th}</tr>
{table_rows}
</table>
</div>

<h2>Metric Definitions</h2>
<div class="definitions">
<dl>
<dt>NDCG@k (Normalized Discounted Cumulative Gain)</dt>
<dd>Measures how well the correct results are ranked toward the top of the result list. A score of 1.0 means all relevant documents are ranked perfectly. @5 and @10 indicate the evaluation considers the top 5 or 10 results.</dd>
<dt>MRR@k (Mean Reciprocal Rank)</dt>
<dd>How quickly the first correct result appears. A score of 1.0 means the correct document is always the first result. 0.5 means it is typically the second result.</dd>
<dt>Recall@k</dt>
<dd>What percentage of all relevant documents were found in the top k results. A recall of 0.92 means 92% of relevant documents were found.</dd>
<dt>Precision@k</dt>
<dd>What percentage of the returned top k results are actually relevant. With single-document relevance and k=10, the maximum is 0.10 (1 relevant out of 10 returned).</dd>
<dt>Latency (ms)</dt>
<dd>Average response time per search query in milliseconds.</dd>
<dt>P95 (ms)</dt>
<dd>95th percentile latency — 95% of queries were faster than this value. Only the slowest 5% exceeded it.</dd>
</dl>
</div>

<h2>Quality Metrics</h2>
<div class="charts">
{canvases}
</div>

<h2>Environment &amp; Controlled Variables</h2>
<div class="meta">
<div>
<h3>Environment</h3>
<table><tr><th>Key</th><th>Value</th></tr>{env_html}</table>
</div>
<div>
<h3>Controlled Variables</h3>
<table><tr><th>Key</th><th>Value</th></tr>{cv_html}</table>
</div>
</div>

<script>
{charts_js}
</script>
</body>
</html>"""

    with open(html_path, "w") as f:
        f.write(html)



def save_results(results, config):
    """Save results to JSON files."""
    out_dir = config["output"]["dir"]
    os.makedirs(out_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    env_info = results.pop("_environment", {})

    # Save aggregate summary
    summary = {
        "timestamp": timestamp,
        "environment": env_info,
        "controlled_variables": {
            "same_queries": True,
            "interleaved_execution": True,
            "warmup_queries": 3,
            "num_runs": next(iter(results.values()))["aggregate"].get("num_runs", 1),
            "same_opensearch_cluster": env_info.get("opensearch_url", ""),
            "same_dataset": True,
        },
        "config": {
            "approaches": config["approaches"],
            "k_values": config["evaluation"]["k_values"],
            "metrics": config["evaluation"]["metrics"],
        },
        "results": {name: data["aggregate"] for name, data in results.items()},
    }
    summary_path = os.path.join(out_dir, f"benchmark_summary_{timestamp}.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved: {summary_path}")

    # Save per-query details
    if config["output"].get("save_per_query", False):
        detail_path = os.path.join(out_dir, f"benchmark_detail_{timestamp}.json")
        detail = {
            name: data["per_query"] for name, data in results.items()
        }
        with open(detail_path, "w") as f:
            json.dump(detail, f, indent=2)
        print(f"Details saved: {detail_path}")

    # Generate HTML report
    html_path = os.path.join(out_dir, f"benchmark_report_{timestamp}.html")
    generate_html_report(summary, html_path)
    print(f"HTML report: {html_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Search Quality Benchmark")
    parser.add_argument("--config", default="benchmark_config.yaml",
                        help="Path to config file")
    parser.add_argument("--max-queries", type=int, default=None,
                        help="Limit number of queries (for quick testing)")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    results = run_benchmark(config, max_queries=args.max_queries)
    print_summary_table(results, config)
    save_results(results, config)


if __name__ == "__main__":
    main()
