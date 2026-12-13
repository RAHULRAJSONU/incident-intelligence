
from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "Incident Intelligence"
    environment: str = "local"

    database_url: SecretStr

    jina_endpoint: str
    jina_api_key: SecretStr
    jina_embedding_model: str = "jina-embeddings-v3"

    groq_api_key: SecretStr
    groq_model: str = "qwen/qwen3.8-27b"

    typesafe_api_key: SecretStr

    vector_table_name: str
    embedding_dimension: int = 1024

    chunk_size: int = 800
    chunk_overlap: int = 120

    retrieval_top_k: int = 5


@lru_cache
def get_settings() -> Settings:
    return Settings()
