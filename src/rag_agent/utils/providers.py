"""Provider configuration for OpenAI embeddings."""

import os

import openai


def get_embedding_client() -> openai.AsyncOpenAI:
    """Get OpenAI client for embeddings.

    Returns:
        Configured OpenAI client for embeddings

    """
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable is required")

    return openai.AsyncOpenAI(api_key=api_key)


def get_embedding_model() -> str:
    """Get embedding model name.

    Returns:
        Embedding model name

    """
    return os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
