import asyncio

from incident_intelligence.ingestion.loader import load_documents
from incident_intelligence.ingestion.pipeline import chunk_documents

documents = load_documents(
    "src/incident_intelligence/data/raw/documents.json"
)

chunks = chunk_documents(documents)

print("Source documents:", len(documents))
print("Generated chunks:", len(chunks))
print("First chunk ID:", chunks[0].id)
print("Metadata:", chunks[0].metadata)