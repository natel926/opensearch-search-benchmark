# Setting Up a Local OpenSearch Cluster

This guide sets up a 2-node OpenSearch cluster with OpenSearch Dashboards using Docker Compose, pre-configured for ML Commons operations.

## Prerequisites

- Docker and Docker Compose installed
- At least 4GB of available RAM

## Step 1: Create docker-compose.yml

```yaml
version: '3'
services:
  opensearch-node1:
    image: opensearchproject/opensearch:3.0.0
    container_name: opensearch-node1
    environment:
      - cluster.name=opensearch-cluster
      - node.name=opensearch-node1
      - discovery.seed_hosts=opensearch-node1,opensearch-node2
      - cluster.initial_cluster_manager_nodes=opensearch-node1,opensearch-node2
      - bootstrap.memory_lock=true
      - OPENSEARCH_JAVA_OPTS=-Xms512m -Xmx512m
      - OPENSEARCH_INITIAL_ADMIN_PASSWORD=MyPassword123!
      - plugins.ml_commons.only_run_on_ml_node=false
      - plugins.ml_commons.model_access_control_enabled=false
      - plugins.ml_commons.native_memory_threshold=99
      - plugins.ml_commons.allow_registering_model_via_url=true
    ulimits:
      memlock: { soft: -1, hard: -1 }
      nofile: { soft: 65536, hard: 65536 }
    volumes:
      - opensearch-data1:/usr/share/opensearch/data
    ports:
      - 9200:9200
      - 9600:9600
    networks:
      - opensearch-net

  opensearch-node2:
    image: opensearchproject/opensearch:3.0.0
    container_name: opensearch-node2
    environment:
      - cluster.name=opensearch-cluster
      - node.name=opensearch-node2
      - discovery.seed_hosts=opensearch-node1,opensearch-node2
      - cluster.initial_cluster_manager_nodes=opensearch-node1,opensearch-node2
      - bootstrap.memory_lock=true
      - OPENSEARCH_JAVA_OPTS=-Xms512m -Xmx512m
      - OPENSEARCH_INITIAL_ADMIN_PASSWORD=MyPassword123!
      - plugins.ml_commons.only_run_on_ml_node=false
      - plugins.ml_commons.model_access_control_enabled=false
      - plugins.ml_commons.native_memory_threshold=99
      - plugins.ml_commons.allow_registering_model_via_url=true
    ulimits:
      memlock: { soft: -1, hard: -1 }
      nofile: { soft: 65536, hard: 65536 }
    volumes:
      - opensearch-data2:/usr/share/opensearch/data
    networks:
      - opensearch-net

  opensearch-dashboards:
    image: opensearchproject/opensearch-dashboards:3.0.0
    container_name: opensearch-dashboards
    ports:
      - 5601:5601
    environment:
      OPENSEARCH_HOSTS: '["https://opensearch-node1:9200","https://opensearch-node2:9200"]'
    networks:
      - opensearch-net

volumes:
  opensearch-data1:
  opensearch-data2:

networks:
  opensearch-net:
```

## Step 2: Start the cluster

```bash
docker compose up -d
```

Wait about 30 seconds for the cluster to initialize.

## Step 3: Verify

```bash
curl -sk -u admin:MyPassword123! https://localhost:9200
```

## Accessing Dev Tools

Open `http://localhost:5601` → log in with `admin` / `MyPassword123!` → Menu → Dev Tools.

## ML Commons Settings

| Setting | Value | Why |
|---------|-------|-----|
| `only_run_on_ml_node=false` | Run ML on any node | Dev clusters don't have dedicated ML nodes |
| `model_access_control_enabled=false` | No model access control | Simplifies setup |
| `native_memory_threshold=99` | 99% memory threshold | Prevents circuit breaker errors during model registration |
| `allow_registering_model_via_url=true` | Allow URL-based model registration | Needed for remote model connectors |
