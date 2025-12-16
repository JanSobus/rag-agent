# Dockerfile for RAG Agent
FROM python:3.13-slim

# Install system dependencies including PostgreSQL client and OpenGL libraries for OpenCV
RUN apt-get update && apt-get install -y \
    build-essential \
    gcc \
    postgresql-client \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Install UV package manager
RUN pip install --no-cache-dir uv

# Copy application code (src layout)
COPY src/ ./src/

# Copy dependency files
COPY pyproject.toml uv.lock* README.md ./

# Install Python dependencies
RUN uv sync --frozen || uv sync



# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import asyncpg; import sys; sys.exit(0)"

# Default: run the CLI agent
CMD ["uv", "run", "rag-cli"]
