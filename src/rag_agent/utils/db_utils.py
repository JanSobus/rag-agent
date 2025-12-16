"""Database utilities for PostgreSQL connection pool."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import asyncpg

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from asyncpg.pool import Pool

logger = logging.getLogger(__name__)


class DatabasePool:

    """Manages PostgreSQL connection pool."""

    def __init__(self, database_url: str | None = None) -> None:
        """Initialize database pool.

        Args:
            database_url: PostgreSQL connection URL (reads from DATABASE_URL env if not provided)

        """
        self._database_url = database_url
        self.pool: Pool | None = None

    @property
    def database_url(self) -> str:
        """Get database URL, reading from environment if not set."""
        if self._database_url:
            return self._database_url
        url = os.getenv("DATABASE_URL")
        if not url:
            raise ValueError("DATABASE_URL environment variable not set")
        return url

    async def initialize(self) -> None:
        """Create connection pool."""
        if not self.pool:
            self.pool = await asyncpg.create_pool(
                self.database_url,
                min_size=5,
                max_size=20,
                max_inactive_connection_lifetime=300,
                command_timeout=60,
            )
            logger.info("Database connection pool initialized")

    async def close(self) -> None:
        """Close connection pool."""
        if self.pool:
            await self.pool.close()
            self.pool = None
            logger.info("Database connection pool closed")

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[asyncpg.Connection]:
        """Acquire a connection from the pool."""
        if not self.pool:
            await self.initialize()

        async with self.pool.acquire() as connection:
            yield connection


# Global database pool instance (lazy - doesn't check env vars until first use)
db_pool = DatabasePool()


async def initialize_database() -> None:
    """Initialize database connection pool."""
    await db_pool.initialize()


async def close_database() -> None:
    """Close database connection pool."""
    await db_pool.close()
