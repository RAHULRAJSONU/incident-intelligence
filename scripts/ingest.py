
from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from langchain_postgres import PGEngine, PGVectorStore

from incident_intelligence.config import get_settings
from incident_intelligence.embeddings.jina import JinaEmbeddings
from incident_intelligence.ingestion.loader import load_documents
from incident_intelligence.ingestion.pipeline import (
    chunk_documents,
    ingest_documents,
)
from incident_intelligence.retrieval.vector_store import create_pg_engine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest incident intelligence documents into PGVector"
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "src/incident_intelligence/data/raw/documents.json"
        ),
        help="Path to source documents JSON",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Number of chunks persisted per batch",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and chunk documents without embedding or persistence",
    )

    return parser.parse_args()


async def run_ingestion(args: argparse.Namespace) -> None:
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")

    if not args.input.is_file():
        raise FileNotFoundError(
            f"Input document file not found: {args.input}"
        )

    documents = load_documents(str(args.input))

    logger.info("Loaded %d source documents", len(documents))

    if args.dry_run:
        chunks = chunk_documents(documents)

        logger.info(
            "Dry run complete: %d documents produced %d chunks",
            len(documents),
            len(chunks),
        )
        return

    settings = get_settings()
    engine: PGEngine | None = None
    embeddings: JinaEmbeddings | None = None

    try:
        engine = create_pg_engine()

        embeddings = JinaEmbeddings()

        vector_store = await PGVectorStore.create(
            engine=engine,
            table_name=settings.vector_table_name,
            embedding_service=embeddings,
        )

        result = await ingest_documents(
            documents=documents,
            vector_store=vector_store,
            batch_size=args.batch_size,
        )

        logger.info(
            "Ingestion completed: documents=%d chunks=%d",
            result.documents_processed,
            result.chunks_created,
        )

    finally:
        if embeddings is not None:
            embeddings.close()

        if engine is not None:
            await engine.close()


def main() -> None:
    args = parse_args()

    asyncio.run(
        run_ingestion(args),
        loop_factory=asyncio.SelectorEventLoop if sys.platform == "win32" else None,
    )


if __name__ == "__main__":
    main()
