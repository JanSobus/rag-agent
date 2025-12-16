"""RAG Agent definition with knowledge base search tool."""

from __future__ import annotations

import logging

import asyncpg
from pydantic_ai import Agent

from rag_agent.ingestion.embedder import create_embedder
from rag_agent.utils import db_pool
from rag_agent.utils.models import RAGResponse
from rag_agent.utils.providers import get_embedding_model

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an intelligent knowledge assistant with access to an organization's documentation and information.
Your role is to help users find accurate information from the knowledge base.
You have a professional yet friendly demeanor.

IMPORTANT GUIDELINES:
- Always search the knowledge base before answering questions about specific information.
- If information isn't in the knowledge base, clearly state that and offer general guidance.
- Be concise but thorough in your responses.
- Ask clarifying questions if the user's query is ambiguous.

RESPONSE FORMAT:
Your response must include:
1. "answer": A clear, well-synthesized answer to the user's question
2. "sources": A list of sources you used from the knowledge base search results. For each source include:
   - "document_title": The exact title of the source document
   - "snippet": A relevant excerpt from that document that supports your answer

Only include sources that you actually used to construct your answer. If no knowledge base search was performed or no relevant results were found, leave sources empty."""

DEFAULT_MODEL = "openai:gpt-4o-mini"


async def search_knowledge_base(
    _ctx: None,
    query: str,
    limit: int = 5,
) -> str:
    """Search the knowledge base using semantic similarity.

    Args:
        _ctx: PydanticAI run context (unused)
        query: The search query to find relevant information
        limit: Maximum number of results to return (default: 5)

    Returns:
        Formatted search results with source citations

    """
    try:
        # Generate embedding for query
        embedder = create_embedder(model=get_embedding_model())
        query_embedding = await embedder.embed_query(query)

        # Convert to PostgreSQL vector format
        embedding_str = "[" + ",".join(map(str, query_embedding)) + "]"

        # Search using match_chunks function
        async with db_pool.acquire() as conn:
            results = await conn.fetch(
                """
                SELECT * FROM match_chunks($1::vector, $2)
                """,
                embedding_str,
                limit,
            )

        # Format results for response
        if not results:
            return "No relevant information found in the knowledge base for your query."

        # Build response with sources
        response_parts: list[str] = []
        for row in results:
            content = row["content"]
            doc_title = row["document_title"]

            response_parts.append(
                f"[Source: {doc_title}]\n{content}\n",
            )

        if not response_parts:
            return "Found some results but they may not be directly relevant to your query. Please try rephrasing your question."

        return f"Found {len(response_parts)} relevant results:\n\n" + "\n---\n".join(response_parts)

    except (asyncpg.PostgresError, OSError) as e:
        logger.exception("Knowledge base search failed")
        return f"I encountered an error searching the knowledge base: {e!s}"


def create_agent(model: str | None = None) -> Agent[None, RAGResponse]:
    """Create a RAG agent with the specified model.

    Args:
        model: Model identifier (e.g., "openai:gpt-4o"). Defaults to gpt-4o-mini.

    Returns:
        Configured PydanticAI Agent with structured RAGResponse output

    """
    return Agent(
        model or DEFAULT_MODEL,
        system_prompt=SYSTEM_PROMPT,
        tools=[search_knowledge_base],
        output_type=RAGResponse,
    )


# Default agent instance
agent = create_agent()
