#!/usr/bin/env python3
"""Command Line Interface for Docling RAG Agent.

Enhanced CLI with colors, formatting, and improved user experience.
"""

from __future__ import annotations

# Load environment variables before importing modules that use them
from dotenv import load_dotenv

load_dotenv()

import argparse
import asyncio
import logging
import os
import sys
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import asyncpg
from pydantic_ai.messages import ModelResponse, ToolCallPart

from rag_agent.agent import agent, create_agent
from rag_agent.utils import close_database, db_pool, initialize_database

if TYPE_CHECKING:
    from rag_agent.utils.models import RAGResponse

logger = logging.getLogger(__name__)

# Constants
_QUERY_PREVIEW_LENGTH = 50


class Colors:

    """ANSI color codes for terminal formatting."""

    BLUE = "\033[94m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    MAGENTA = "\033[95m"
    CYAN = "\033[96m"
    WHITE = "\033[97m"
    BOLD = "\033[1m"
    UNDERLINE = "\033[4m"
    END = "\033[0m"


class RAGAgentCLI:

    """Enhanced CLI for interacting with the RAG Agent."""

    def __init__(self)->None:
        """Initialize CLI."""
        self.message_history = []

    def print_banner(self)->None:
        """Print welcome banner."""
        print(f"\n{Colors.CYAN}{Colors.BOLD}{'=' * 60}")
        print("Docling RAG Knowledge Assistant")
        print("=" * 60)
        print(f"{Colors.WHITE}AI-powered document search with streaming responses")
        print("Type 'exit', 'quit', or Ctrl+C to exit")
        print("Type 'help' for commands")
        print("=" * 60 + f"{Colors.END}\n")

    def print_help(self) -> None:
        """Print help information."""
        help_text = f"""
{Colors.BOLD}Available Commands:{Colors.END}
  {Colors.GREEN}help{Colors.END}           - Show this help message
  {Colors.GREEN}clear{Colors.END}          - Clear conversation history
  {Colors.GREEN}stats{Colors.END}          - Show conversation statistics
  {Colors.GREEN}exit/quit{Colors.END}      - Exit the CLI

{Colors.BOLD}Usage:{Colors.END}
  Simply type your question and press Enter to chat with the agent.
  The agent will search the knowledge base and provide answers with source citations.

{Colors.BOLD}Features:{Colors.END}
  * Semantic search through embedded documents
  * Streaming responses in real-time
  * Conversation history maintained across turns
  * Source citations for all information

{Colors.BOLD}Examples:{Colors.END}
  - "What are the main topics in the knowledge base?"
  - "Tell me about [specific topic from your documents]"
  - "Summarize information about [subject]"
"""
        print(help_text)

    def print_stats(self) -> None:
        """Print conversation statistics."""
        message_count = len(self.message_history)
        print(f"\n{Colors.MAGENTA}{Colors.BOLD}Session Statistics:{Colors.END}")
        print(f"  Messages in history: {message_count}")
        print(f"  Session started: {datetime.now(tz=UTC).strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{Colors.BLUE}{'─' * 60}{Colors.END}\n")

    async def check_database(self) -> bool:
        """Check database connection."""
        try:
            await initialize_database()
            async with db_pool.acquire() as conn:
                result = await conn.fetchval("SELECT 1")
                if result == 1:
                    print(f"{Colors.GREEN}Database connection successful{Colors.END}")

                    # Check for documents
                    doc_count = await conn.fetchval("SELECT COUNT(*) FROM documents")
                    chunk_count = await conn.fetchval("SELECT COUNT(*) FROM chunks")

                    print(f"{Colors.GREEN}Knowledge base ready: {doc_count} documents, {chunk_count} chunks{Colors.END}")
                    return True
                return False
        except asyncpg.PostgresError as e:
            print(f"{Colors.RED}Database connection failed: {e}{Colors.END}")
            return False

    def extract_tool_calls(self, messages: list[Any]) -> list[dict[str, Any]]:
        """Extract tool call information from messages."""
        tools_used = []
        for msg in messages:
            if isinstance(msg, ModelResponse):
                tools_used.extend(
                    {
                        "tool_name": part.tool_name,
                        "args": part.args,
                        "tool_call_id": part.tool_call_id,
                    }
                    for part in msg.parts
                    if isinstance(part, ToolCallPart)
                )
        return tools_used

    def format_tools_used(self, tools: list[dict[str, Any]]) -> str:
        """Format tools used for display."""
        if not tools:
            return ""

        formatted = f"\n{Colors.MAGENTA}{Colors.BOLD}Tools Used:{Colors.END}\n"
        for i, tool in enumerate(tools, 1):
            tool_name = tool.get("tool_name", "unknown")
            args = tool.get("args", {})

            formatted += f"  {Colors.CYAN}{i}. {tool_name}{Colors.END}"

            # Show key arguments for context (handle both dict and other types)
            if args and isinstance(args, dict):
                key_args = []
                if "query" in args:
                    query_str = str(args["query"])
                    query_preview = (
                        query_str[:_QUERY_PREVIEW_LENGTH] + "..."
                        if len(query_str) > _QUERY_PREVIEW_LENGTH
                        else query_str
                    )
                    key_args.append(f"query='{query_preview}'")
                if "limit" in args:
                    key_args.append(f"limit={args['limit']}")

                if key_args:
                    formatted += f" ({', '.join(key_args)})"

            formatted += "\n"

        return formatted

    def format_sources(self, response: RAGResponse) -> str:
        """Format sources from RAG response for display."""
        if not response.sources:
            return ""

        # Truncate snippets for display
        max_snippet_length = 150

        formatted = f"\n{Colors.GREEN}{Colors.BOLD}Sources:{Colors.END}\n"
        for i, source in enumerate(response.sources, 1):
            formatted += f"  {Colors.CYAN}{i}. {source.document_title}{Colors.END}\n"
            snippet = source.snippet
            if len(snippet) > max_snippet_length:
                snippet = snippet[:max_snippet_length].rsplit(" ", 1)[0] + "..."
            # Indent the snippet
            formatted += f'     {Colors.WHITE}"{snippet}"{Colors.END}\n'

        return formatted

    async def stream_chat(self, message: str) -> None:
        """Send message to agent and display streaming response."""
        try:
            print(f"\n{Colors.BOLD}Assistant:{Colors.END} ", end="", flush=True)

            # Stream the response using run_stream with structured output
            async with agent.run_stream(
                message,
                message_history=self.message_history,
            ) as result:
                # Track previous answer length for delta-like streaming
                prev_answer_len = 0
                final_response: RAGResponse | None = None

                # Stream structured output as it builds
                async for partial in result.stream_output():
                    final_response = partial
                    # Print only new characters from the answer field
                    if hasattr(partial, "answer") and partial.answer:
                        new_text = partial.answer[prev_answer_len:]
                        if new_text:
                            print(new_text, end="", flush=True)
                        prev_answer_len = len(partial.answer)

                print()  # New line after streaming completes

                # Update message history for context
                self.message_history = result.all_messages()

                # Display sources from the structured response
                if final_response:
                    print(self.format_sources(final_response))

                # Extract and display tools used in this turn
                new_messages = result.new_messages()
                tools_used = self.extract_tool_calls(new_messages)
                if tools_used:
                    print(self.format_tools_used(tools_used))

            # Print separator
            print(f"{Colors.BLUE}{'─' * 60}{Colors.END}")

        except (asyncpg.PostgresError, OSError) as e:
            print(f"\n{Colors.RED}Error: {e}{Colors.END}")

    async def _handle_command(self, user_input: str) -> bool:
        """Handle CLI commands.

        Args:
            user_input: User input string

        Returns:
            True if should exit, False to continue

        """
        cmd = user_input.lower()
        if cmd in ["exit", "quit", "bye"]:
            print(f"{Colors.CYAN}Thank you for using the knowledge assistant. Goodbye!{Colors.END}")
            return True
        if cmd == "help":
            self.print_help()
        elif cmd == "clear":
            self.message_history = []
            print(f"{Colors.GREEN}Conversation history cleared{Colors.END}")
        elif cmd == "stats":
            self.print_stats()
        else:
            await self.stream_chat(user_input)
        return False

    async def run(self) -> None:
        """Run the CLI main loop."""
        self.print_banner()

        # Check database connection
        if not await self.check_database():
            print(f"{Colors.RED}Cannot connect to database. Please check your DATABASE_URL.{Colors.END}")
            return

        print(f"{Colors.GREEN}Ready to chat! Ask me anything about the knowledge base.{Colors.END}\n")

        try:
            while True:
                try:
                    user_input = input(f"{Colors.BOLD}You: {Colors.END}").strip()
                    if not user_input:
                        continue
                    if await self._handle_command(user_input):
                        break
                except KeyboardInterrupt:
                    print(f"\n{Colors.CYAN}Goodbye!{Colors.END}")
                    break
                except EOFError:
                    print(f"\n{Colors.CYAN}Goodbye!{Colors.END}")
                    break
        except (asyncpg.PostgresError, OSError) as e:
            print(f"{Colors.RED}CLI error: {e}{Colors.END}")
        finally:
            await close_database()


def main() -> None:
    """Run the RAG agent CLI application."""
    global agent  # noqa: PLW0603

    parser = argparse.ArgumentParser(
        description="Enhanced CLI for Docling RAG Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging (shows httpx and other debug logs)",
    )

    parser.add_argument(
        "--model",
        default=None,
        help="Override LLM model (e.g., gpt-4o)",
    )

    args = parser.parse_args()

    # Configure logging - suppress all logs by default unless --verbose
    log_level = logging.DEBUG if args.verbose else logging.WARNING

    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Explicitly suppress httpx logging unless verbose mode
    if not args.verbose:
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)
        logging.getLogger("openai").setLevel(logging.WARNING)

    # Override model if specified
    if args.model:
        agent = create_agent(f"openai:{args.model}")

    # Check required environment variables
    if not os.getenv("DATABASE_URL"):
        print(f"{Colors.RED}DATABASE_URL environment variable is required{Colors.END}")
        sys.exit(1)

    if not os.getenv("OPENAI_API_KEY"):
        print(f"{Colors.RED}OPENAI_API_KEY environment variable is required{Colors.END}")
        sys.exit(1)

    # Create and run CLI
    cli = RAGAgentCLI()

    try:
        asyncio.run(cli.run())
    except KeyboardInterrupt:
        print(f"\n{Colors.CYAN}Goodbye!{Colors.END}")


if __name__ == "__main__":
    main()
