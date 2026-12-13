# Enterprise Incident Intelligence & Root Cause Analysis RAG Dataset

## 1. Dataset Description

This is a synthetic enterprise engineering knowledge corpus created for the **Enterprise Incident Intelligence & Root Cause Analysis Search System** project. It models **KestrelWorks Inc.**, a fictional B2B commerce and billing SaaS company operating the **KestrelCloud** distributed microservices platform across AWS (`us-east-1` and `us-west-2`), Amazon EKS (Kubernetes), Java 21, Spring Boot 3.3, PostgreSQL (Aurora Global Database / RDS), Apache Kafka, Redis Cluster, Resilience4j, OAuth2/JWT, and OpenTelemetry.

The dataset is designed specifically to benchmark and demonstrate production-grade **Hybrid RAG** techniques in Python:

- **BM25 lexical search** (exact error codes, metric names, incident IDs, configuration keys, and service names)
- **Dense vector semantic search** (paraphrased incident descriptions and conceptual symptom queries)
- **Reciprocal Rank Fusion (RRF)** combining sparse and dense retrieval rankings
- **Cross-encoder reranking** and metadata-filtered retrieval (by `document_type`, `service`, `severity`, `access_groups`)
- **Information Retrieval evaluation** (`Precision@K`, `Recall@K`, `MRR`, `nDCG`)

All organizations, services, incidents, employees, URLs (`.invalid` RFC 2606 domain), and identifiers are 100% fictional.

---

## 2. Corpus Files & Schemas

### `documents.json`

A JSON array of **24** richly structured technical documents. Each object conforms to:

| Field | Type | Description |
| :--- | :--- | :--- |
| `id` | `string` | Unique identifier (`INC-1001`..`INC-1008`, `RB-2001`..`RB-2006`, `ADR-3001`..`ADR-3005`, `PRD-4001`..`PRD-4005`) |
| `title` | `string` | Document title |
| `document_type` | `string` | One of `postmortem`, `runbook`, `adr`, `prd` |
| `service` | `string` | Primary owning microservice (`customer-api`, `order-processor`, `catalog-cache-service`, `billing-engine`, `auth-token-service`, `edge-gateway`, `telemetry-collector`) |
| `created_at` | `string` | ISO-8601 date (`YYYY-MM-DD`) |
| `updated_at` | `string` | ISO-8601 date (`YYYY-MM-DD`) |
| `severity` | `string \| null` | `SEV-1` or `SEV-2` for postmortems; `null` for runbooks, ADRs, and PRDs |
| `status` | `string` | `approved` (postmortems, runbooks, PRDs) or `accepted` (ADRs) |
| `author` | `string` | Fictional author name |
| `tags` | `string[]` | Topical tags for filtering and faceted search |
| `access_groups` | `string[]` | Simulated RBAC groups (`engineering`, `sre`, `security`, `architecture`, `product`, `data-platform`, `observability`, `platform`) |
| `source_url` | `string` | Fictional Confluence URL (`https://confluence.example.invalid/docs/<ID>`) |
| `summary` | `string` | Concise 1–2 sentence executive summary |
| `content` | `string` | Full Markdown document body (~380–540 words) |

### `evaluation_queries.json`

A JSON array of **34** grounded engineering evaluation queries (`Q-001`..`Q-034`):

| Field | Type | Description |
| :--- | :--- | :--- |
| `query_id` | `string` | Unique query identifier (`Q-001`..`Q-034`) |
| `query` | `string` | Natural-language or keyword-heavy engineering query |
| `relevant_document_ids` | `string[]` | Ground-truth relevant document IDs verified to contain supporting evidence |
| `expected_answer_facts` | `string[]` | Key technical facts expected in a synthesized RAG response |
| `query_type` | `string` | Primary category: `keyword` (9), `semantic` (11), `troubleshooting` (7), `cross-document` (7) |
| `difficulty` | `string` | `easy`, `medium`, or `hard` |

### `dataset_manifest.json`

Metadata describing dataset name, version, generation timestamp, counts, schema version, and synthetic-data declaration.

---

## 3. Document Category Counts

| Document Type | Prefix | Count |
| :--- | :--- | :---: |
| Postmortems / RCA Reports (`postmortem`) | `INC-10xx` | 8 |
| Operational Runbooks (`runbook`) | `RB-20xx` | 6 |
| Architecture Decision Records (`adr`) | `ADR-30xx` | 5 |
| Product Requirements Documents (`prd`) | `PRD-40xx` | 5 |
| **Total** | | **24** |

---

## 4. Technical Scenario Coverage

Every technical scenario spans multiple documents with deliberate cross-references and lexical-vs-semantic variation:

| Scenario | Primary Documents |
| :--- | :--- |
| Database connection pool exhaustion (HikariCP) | `INC-1001`, `INC-1008`, `RB-2001`, `PRD-4001`, `PRD-4002` |
| Retry storms and retry amplification | `INC-1001`, `INC-1006`, `ADR-3002`, `RB-2006` |
| Kafka consumer lag & rebalance loops | `INC-1002`, `RB-2002`, `ADR-3004`, `PRD-4002` |
| JVM heap pressure, ThreadLocal leaks & OOMKilled | `INC-1004`, `RB-2004`, `ADR-3001`, `PRD-4004` |
| Kubernetes CFS CPU throttling | `INC-1004`, `INC-1007`, `RB-2004`, `ADR-3001`, `PRD-4004` |
| Distributed cache stampede (Redis) | `INC-1003`, `INC-1005`, `RB-2003`, `ADR-3003`, `PRD-4003` |
| OAuth2 / JWT expiration, JWKS rotation & clock skew | `INC-1005`, `INC-1008`, `RB-2005`, `ADR-3005`, `PRD-4001` |
| Deployment rollback & isolated readiness probes | `INC-1001`, `INC-1005`, `RB-2001`, `RB-2006`, `ADR-3002`, `PRD-4001` |
| API rate limiting & tenant quota exhaustion | `INC-1006`, `RB-2006`, `PRD-4005` |
| Distributed tracing & W3C `traceparent` correlation | `INC-1007`, `ADR-3001`, `PRD-4004` |
| Java 21 virtual threads & carrier-thread pinning | `INC-1004`, `INC-1007`, `RB-2004`, `ADR-3001`, `PRD-4004` |
| Circuit breaker design (Resilience4j) | `INC-1006`, `RB-2006`, `ADR-3002`, `PRD-4003`, `PRD-4005` |
| PostgreSQL slow queries & row/table lock contention | `INC-1001`, `INC-1002`, `INC-1003`, `RB-2001` |
| Multi-region AWS failover (`us-east-1` -> `us-west-2`) | `INC-1008`, `RB-2001`, `RB-2005`, `ADR-3005`, `PRD-4002` |
| Idempotency & duplicate Kafka event processing | `INC-1002`, `RB-2002`, `ADR-3004`, `PRD-4002` |
| Graceful degradation during downstream outages | `INC-1003`, `INC-1006`, `RB-2003`, `ADR-3002`, `ADR-3003`, `PRD-4003`, `PRD-4005` |

---

## 5. Suggested Python Loading Examples

### Loading Corpus and Evaluation Queries

```python
import json
from pathlib import Path

data_dir = Path(".")
documents = json.loads((data_dir / "documents.json").read_text(encoding="utf-8"))
queries = json.loads((data_dir / "evaluation_queries.json").read_text(encoding="utf-8"))

doc_by_id = {doc["id"]: doc for doc in documents}
print(f"Loaded {len(documents)} documents and {len(queries)} evaluation queries.")
```

### Section-Aware Chunking with Metadata Preservation

```python
def chunk_document(doc: dict) -> list[dict]:
    """Split a Markdown document on level-2 headings while preserving metadata."""
    sections = doc["content"].split("\n## ")
    chunks = []
    for idx, section in enumerate(sections):
        text = section if idx == 0 else f"## {section}"
        chunks.append({
            "chunk_id": f"{doc['id']}#sec-{idx}",
            "doc_id": doc["id"],
            "document_type": doc["document_type"],
            "service": doc["service"],
            "severity": doc["severity"],
            "access_groups": doc["access_groups"],
            "text": f"{doc['title']}\nSummary: {doc['summary']}\n\n{text}",
        })
    return chunks

all_chunks = [chunk for doc in documents for chunk in chunk_document(doc)]
```

---

## 6. Hybrid RAG & Evaluation Guidance

### BM25 Lexical Retrieval (`rank_bm25`)
Index `title + summary + tags + content` with code/identifier-friendly tokenization (preserving underscores, dots, and hyphens such as `SQLTransientConnectionException`, `max.poll.interval.ms`, `INC-1001`, and `hikaricp_connections_pending`). BM25 excels on the **keyword** queries (`Q-001`–`Q-009`).

### Dense Vector Retrieval
Embed document chunks using a technical/general embedding model (e.g., `BAAI/bge-large-en-v1.5`, `intfloat/e5-large-v2`, or `text-embedding-3-large`). Dense retrieval outperforms BM25 on the **semantic** paraphrase queries (`Q-010`–`Q-020`), where user phrasing (*"requests piling up waiting for database access"*, *"lightweight Java threads running out of RAM"*) avoids exact corpus identifiers (*"HikariCP connection pool saturation"*, *"VirtualThread ThreadLocal OOMKilled"*).

### Reciprocal Rank Fusion (RRF) & Reranking
Combine sparse (`rank_bm25`) and dense ranked lists using RRF:

$$\text{RRF}(d) = \sum_{r \in \{\text{BM25}, \text{Vector}\}} \frac{1}{k + \text{rank}_r(d)}, \quad k = 60$$

If indexing section-level chunks, aggregate chunk scores by parent `doc_id` (e.g., max-chunk score or top-k chunk sum) before computing document-level metrics, then pass the top 15–20 candidates into a cross-encoder reranker (e.g., `BAAI/bge-reranker-large`) to boost multi-hop precision on **cross-document** queries (`Q-028`–`Q-034`).

### Retrieval Evaluation Metrics
Evaluate against `relevant_document_ids` using:
- **Precision@K** (`K = 3, 5`): Fraction of top-K retrieved documents that are relevant.
- **Recall@K** (`K = 3, 5, 10`): Especially informative for `cross-document` queries with 3–5 relevant documents.
- **MRR (Mean Reciprocal Rank)**: Measures how quickly the first relevant document appears (critical for `troubleshooting` and `keyword` queries).
- **nDCG@K**: Rewards ranking all relevant multi-hop documents near the top.
- **Answer Faithfulness / Fact Coverage**: Verify LLM-synthesized answers against `expected_answer_facts`.

---

## 7. Dataset Limitations

1. **Corpus Scale**: At 24 documents (~380–540 words each), the corpus fits in memory and is tailored for rapid experimentation, ablation studies, and metric benchmarking rather than large-scale ANN index stress testing.
2. **Binary Relevance Labels**: `relevant_document_ids` provides binary relevance judgments rather than graded 0–3 relevance scores.
3. **Single-Organization Scope**: Vocabulary reflects a Java 21 / Spring Boot / AWS / PostgreSQL / Kafka / Redis stack; cross-domain generalization is out of scope.
4. **Synthetic Nature**: All incident metrics, timestamps, and postmortem narratives are authored synthetically and do not represent real production telemetry distributions.
