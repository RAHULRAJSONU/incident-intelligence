
from langchain_groq import ChatGroq

from incident_intelligence.config import get_settings


def create_chat_model() -> ChatGroq:
    settings = get_settings()

    return ChatGroq(
        api_key=settings.groq_api_key.get_secret_value(),
        model=settings.groq_model,
        temperature=0,
        max_retries=2,
    )
