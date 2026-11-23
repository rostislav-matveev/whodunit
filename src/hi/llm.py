"""Chat models through OpenRouter's OpenAI-compatible API.
Minimal for now; cost tracking comes with Phase A.1."""

from langchain_openai import ChatOpenAI

from .models import Models, OPENROUTER_API_KEY, OPENROUTER_URL

__all__ = ["chat_model"]


def chat_model(name, **kwargs):
    """ChatOpenAI for a model by short name, e.g. 'gpt-4.1-mini';
    kwargs (temperature, ...) go to ChatOpenAI."""
    return ChatOpenAI(model=Models[name].id, base_url=OPENROUTER_URL,
                      api_key=OPENROUTER_API_KEY, **kwargs)
