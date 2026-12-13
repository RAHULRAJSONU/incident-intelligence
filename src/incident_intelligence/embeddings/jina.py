from typing import Any
import httpx
from langchain_core.embeddings import Embeddings
from incident_intelligence.config import get_settings

class JinaEmbeddings(Embeddings):

    def __init__(self) -> None:
        settings = get_settings()

        self.endpoint = settings.jina_endpoint
        self.api_key = settings.jina_api_key.get_secret_value()
        self.model = settings.jina_embedding_model

        self.client = httpx.Client(
            timeout=httpx.Timeout(30.0, connect=5.0)
        )

    def _embed(
        self,
        texts: list[str],
        task: str,
    ) -> list[list[float]]:
        response = self.client.post(
            self.endpoint,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            },
            json={
                "model": self.model,
                "task": task,
                "input": texts
            }
        )

        response.raise_for_status()

        payload: dict[str, Any] = response.json()

        items = sorted(
            payload["data"],
            key=lambda item: item["index"]
        )

        return [item["embedding"] for item in items]

    def embed_documents(
        self,
        texts: list[str]
    ) -> list[list[float]]:
        return self._embed(texts, "retrieval.passage")

    def embed_query(self, text: str) -> list[float]:
        vectors = self._embed([text], "retrieval.query")
        return vectors[0]

    def close(self) -> None:
        self.client.close()