
import argparse
import asyncio
import json
import logging
import math
import selectors
import sys
from pathlib import Path

from langchain_postgres import PGVectorStore
from sqlalchemy.ext.asyncio import create_async_engine

from incident_intelligence.config import get_settings
from incident_intelligence.embeddings.jina import JinaEmbeddings
from incident_intelligence.retrieval.lexical_store import lexical_search
from incident_intelligence.retrieval.hybrid_retriever import hybrid_search
from incident_intelligence.retrieval.vector_store import create_pg_engine


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)

logger = logging.getLogger(__name__)

TABLE_NAME = "incident_chunks"
K_VALUES = (1, 3, 5, 10)


def load_queries(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))

    if isinstance(payload, list):
        queries = payload
    elif isinstance(payload, dict):
        queries = (
            payload.get("queries")
            or payload.get("eval_queries")
            or payload.get("data")
        )
    else:
        raise ValueError("Unsupported evaluation JSON structure")

    if not isinstance(queries, list):
        raise ValueError("Expected a list of evaluation queries")

    if not queries:
        raise ValueError("Evaluation query list is empty")

    required = {
        "query_id",
        "query",
        "relevant_document_ids",
    }

    for item in queries:
        if not isinstance(item, dict):
            raise ValueError("Each evaluation query must be a JSON object")

        missing = required - item.keys()

        if missing:
            raise ValueError(
                f"{item.get('query_id', '<unknown>')} "
                f"missing fields: {sorted(missing)}"
            )

        if not isinstance(item["relevant_document_ids"], list):
            raise ValueError(
                f"{item['query_id']}: relevant_document_ids must be a list"
            )

        if not item["relevant_document_ids"]:
            raise ValueError(
                f"{item['query_id']}: relevant_document_ids cannot be empty"
            )

    return queries


def deduplicate_by_document(results) -> list[str]:
    """
    Keep the rank of the first retrieved chunk for each document.

    Assumes similarity_search returns chunks ordered by relevance.
    """
    ranked_ids = []
    seen = set()

    for doc in results:
        document_id = (
            doc.metadata.get("document_id")
            or doc.metadata.get("id")
        )

        if document_id and document_id not in seen:
            seen.add(document_id)
            ranked_ids.append(document_id)

    return ranked_ids


def document_ids_from_results(results, mode: str) -> list[str]:
    """
    Normalize dense LangChain Documents and lexical/hybrid dictionaries
    into a ranked list of unique source document IDs.
    """
    ranked_ids = []
    seen = set()

    for result in results:
        if mode == "dense":
            metadata = result.metadata
        else:
            metadata = result.get("metadata", {})

        document_id = (
            metadata.get("document_id")
            or metadata.get("id")
        )

        if document_id and document_id not in seen:
            seen.add(document_id)
            ranked_ids.append(document_id)

    return ranked_ids


def recall_at_k(ranked_ids, relevant_ids, k):
    if not relevant_ids:
        return 0.0

    retrieved_relevant = set(ranked_ids[:k]) & relevant_ids

    return len(retrieved_relevant) / len(relevant_ids)


def hit_rate_at_k(ranked_ids, relevant_ids, k):
    return float(bool(set(ranked_ids[:k]) & relevant_ids))


def reciprocal_rank_at_k(ranked_ids, relevant_ids, k):
    for rank, document_id in enumerate(ranked_ids[:k], start=1):
        if document_id in relevant_ids:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(ranked_ids, relevant_ids, k):
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, document_id in enumerate(ranked_ids[:k], start=1)
        if document_id in relevant_ids
    )

    ideal_relevant_count = min(len(relevant_ids), k)

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_relevant_count + 1)
    )

    return dcg / idcg if idcg else 0.0


def calculate_metrics(ranked_ids, relevant_ids):
    metrics = {}

    for k in K_VALUES:
        metrics[f"recall@{k}"] = recall_at_k(
            ranked_ids,
            relevant_ids,
            k,
        )

        metrics[f"hit_rate@{k}"] = hit_rate_at_k(
            ranked_ids,
            relevant_ids,
            k,
        )

        metrics[f"mrr@{k}"] = reciprocal_rank_at_k(
            ranked_ids,
            relevant_ids,
            k,
        )

        metrics[f"ndcg@{k}"] = ndcg_at_k(
            ranked_ids,
            relevant_ids,
            k,
        )

    return metrics


async def evaluate(
    input_path: Path,
    output_path: Path,
    top_k: int,
    candidate_k: int,
    mode: str,
):
    if top_k <= 0:
        raise ValueError("--top-k must be greater than zero")

    if candidate_k <= 0:
        raise ValueError("--candidate-k must be greater than zero")

    if candidate_k < top_k:
        raise ValueError(
            "--candidate-k should be greater than or equal to --top-k"
        )

    queries = load_queries(input_path)

    embeddings = JinaEmbeddings()
    engine = create_pg_engine()

    settings = get_settings()

    lexical_engine = create_async_engine(
        url=settings.database_url.get_secret_value()
    )

    try:
        vector_store = await PGVectorStore.create(
            engine=engine,
            table_name=TABLE_NAME,
            embedding_service=embeddings,
        )

        per_query = []

        for item in queries:
            relevant_ids = set(item["relevant_document_ids"])

            if mode == "dense":
                results = await vector_store.asimilarity_search(
                    query=item["query"],
                    k=candidate_k,
                )

            elif mode == "lexical":
                results = await lexical_search(
                    lexical_engine,
                    item["query"],
                    k=candidate_k,
                )

            elif mode == "hybrid":
                results = await hybrid_search(
                    vector_store,
                    lexical_engine,
                    item["query"],
                    candidate_k=candidate_k,
                    top_k=candidate_k,
                )

            else:
                raise ValueError(
                    f"Unsupported retrieval mode: {mode}"
                )

            candidate_document_ids = document_ids_from_results(
                results,
                mode,
            )

            ranked_ids = candidate_document_ids[:top_k]

            metrics = calculate_metrics(
                ranked_ids,
                relevant_ids,
            )

            per_query.append(
                {
                    "query_id": item["query_id"],
                    "query": item["query"],
                    "query_type": item.get("query_type"),
                    "difficulty": item.get("difficulty"),
                    "relevant_document_ids": sorted(relevant_ids),
                    "candidate_document_count": len(
                        candidate_document_ids
                    ),
                    "retrieved_document_ids": ranked_ids,
                    "metrics": metrics,
                }
            )

            logger.info(
                "%s | mode=%s | Recall@5=%.3f | MRR@5=%.3f | Retrieved=%s",
                item["query_id"],
                mode,
                metrics["recall@5"],
                metrics["mrr@5"],
                ranked_ids[:5],
            )

        metric_names = (
            per_query[0]["metrics"].keys()
            if per_query
            else []
        )

        aggregate = {
            metric: sum(
                row["metrics"][metric]
                for row in per_query
            ) / len(per_query)
            for metric in metric_names
        } if per_query else {}

        report = {
            "retrieval_mode": mode,
            "query_count": len(queries),
            "top_k": top_k,
            "candidate_k": candidate_k,
            "aggregate_metrics": aggregate,
            "per_query": per_query,
        }

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

        logger.info(
            "Evaluation complete: %d queries, mode=%s",
            len(queries),
            mode,
        )

        logger.info(
            "Aggregate metrics: %s",
            json.dumps(aggregate, indent=2),
        )

        logger.info(
            "Report saved to %s",
            output_path,
        )

    finally:
        close = getattr(embeddings, "close", None)

        if callable(close):
            close()

        await lexical_engine.dispose()
        await engine.close()


def selector_loop_factory():
    loop = asyncio.SelectorEventLoop(
        selectors.SelectSelector()
    )
    asyncio.set_event_loop(loop)
    return loop


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate document-level incident retrieval"
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Evaluation dataset JSON",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/retrieval-evaluation.json"),
        help="Output report JSON path",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of unique documents evaluated",
    )

    parser.add_argument(
        "--candidate-k",
        type=int,
        default=40,
        help="Number of chunks retrieved before deduplication",
    )

    parser.add_argument(
        "--mode",
        choices=("dense", "lexical", "hybrid"),
        default="dense",
        help="Retrieval strategy to evaluate",
    )

    args = parser.parse_args()

    run = lambda: evaluate(
        args.input,
        args.output,
        args.top_k,
        args.candidate_k,
        args.mode,
    )

    if sys.platform == "win32":
        asyncio.run(
            run(),
            loop_factory=selector_loop_factory,
        )
    else:
        asyncio.run(run())


if __name__ == "__main__":
    main()
