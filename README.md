# RAG Agent

An intelligent text-based CLI agent that provides conversational access to a knowledge base stored in PostgreSQL with PGVector. Uses RAG (Retrieval Augmented Generation) to search through embedded documents and provide contextual, accurate responses with source citations. Supports multiple document formats.


## Features

- 💬 Interactive text-based CLI with streaming responses
- 🔍 Semantic search through vector-embedded documents
- 📚 Context-aware responses using RAG pipeline
- 🎯 Source citation for all information provided
- 🔄 Real-time streaming text output as tokens arrive
- 💾 PostgreSQL/PGVector for scalable knowledge storage
- 🧠 Conversation history maintained across turns

## Prerequisites

- Python 3.13 or later
- PostgreSQL with PGVector extension (Supabase, Neon, self-hosted Postgres, etc.)
- API Keys:
  - OpenAI API key (for embeddings and LLM)

## Quick Start

### 1. Install Dependencies

```bash
# Install dependencies using UV
uv sync
```

### 2. Set Up Environment Variables

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

Required variables:
- `DATABASE_URL` - PostgreSQL connection string with PGVector extension
  - Example: `postgresql://user:password@localhost:5432/dbname`
  - Supabase: `postgresql://postgres.[project-ref]:[password]@aws-0-[region].pooler.supabase.com:5432/postgres`
  - Neon: `postgresql://[user]:[password]@[endpoint].neon.tech/[dbname]`

- `OPENAI_API_KEY` - OpenAI API key for embeddings and LLM
  - Get from: https://platform.openai.com/api-keys

Optional variables:
- `LLM_CHOICE` - OpenAI model to use (default: `gpt-4o-mini`)
- `EMBEDDING_MODEL` - Embedding model (default: `text-embedding-3-small`)
- `LOG_LEVEL` - Logging level (default: `INFO`)

### 3. Configure Database

You must set up your PostgreSQL database with the PGVector extension and create the required schema:

1. **Enable PGVector extension** in your database (most cloud providers have this pre-installed)
   ```sql
   CREATE EXTENSION IF NOT EXISTS vector;
   ```

2. **Run the schema file** to create tables and functions:
   ```bash
   # In the SQL editor in Supabase/Neon, run:
   sql/schema.sql

   # Or using psql
   psql $DATABASE_URL < sql/schema.sql
   ```

The schema file (`sql/schema.sql`) creates:
- `documents` table for storing original documents with metadata
- `chunks` table for text chunks with 1536-dimensional embeddings
- `match_chunks()` function for vector similarity search

### 4. Ingest Documents

Add your documents to the `documents/` folder. **Multiple formats supported via Docling**:

**Supported Formats:**
- 📄 **PDF** (`.pdf`)
- 📝 **Word** (`.docx`, `.doc`)
- 📊 **PowerPoint** (`.pptx`, `.ppt`)
- 📈 **Excel** (`.xlsx`, `.xls`)
- 🌐 **HTML** (`.html`, `.htm`)
- 📋 **Markdown** (`.md`, `.markdown`)
- 📃 **Text** (`.txt`)


```bash
# Ingest all supported documents in the documents/ folder
# NOTE: By default, this CLEARS existing data before ingestion
uv run rag-ingest --documents documents/

# Adjust chunk size (default: 1000)
uv run rag-ingest --documents documents/ --chunk-size 800
```

**⚠️ Important:** In this POC the ingestion process **automatically deletes all existing documents and chunks** from the database before adding new documents. This ensures a clean state and prevents duplicate data.

The ingestion pipeline will:
1. **Auto-detect file type** and use Docling for PDFs, Office docs, HTML
2. **Convert to Markdown** for consistent processing
3. **Split into semantic chunks** with configurable size
4. **Generate embeddings** using OpenAI
5. **Store in PostgreSQL** with PGVector for similarity search

### 5. Run the Agent

```bash
# Run the RAG Agent CLI
uv run rag-cli

# Run with verbose/debug logging
uv run rag-cli --verbose
```

**Features:**
- 🎨 **Colored output** for better readability
- 📊 **Session statistics** (`stats` command)
- 🔄 **Clear history** (`clear` command)
- 💡 **Built-in help** (`help` command)
- ✅ **Database health check** on startup
- 🔍 **Real-time streaming** responses

**Available commands:**
- `help` - Show help information
- `clear` - Clear conversation history
- `stats` - Show session statistics
- `exit` or `quit` - Exit the CLI

**Example interaction:**
```
============================================================
🤖 Docling RAG Knowledge Assistant
============================================================
AI-powered document search with streaming responses
Type 'exit', 'quit', or Ctrl+C to exit
Type 'help' for commands
============================================================

✓ Database connection successful
✓ Knowledge base ready: 20 documents, 156 chunks
Ready to chat! Ask me anything about the knowledge base.

You: What topics are covered in the knowledge base?
🤖 Assistant: Based on the knowledge base, the main topics include...

────────────────────────────────────────────────────────────
You: quit
👋 Thank you for using the knowledge assistant. Goodbye!
```

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│   CLI User  │────▶│  RAG Agent   │────▶│ PostgreSQL  │
│   (Input)   │     │ (PydanticAI) │     │  PGVector   │
└─────────────┘     └──────────────┘     └─────────────┘
                           │
                    ┌──────┴──────┐
                    │             │
              ┌─────▼────┐  ┌────▼─────┐
              │  OpenAI  │  │  OpenAI  │
              │   LLM    │  │Embeddings│
              └──────────┘  └──────────┘
```

## Key Components

### RAG Agent

The main agent (`agent.py`) that:
- Manages database connections with connection pooling
- Handles interactive CLI with streaming responses
- Performs knowledge base searches via RAG
- Tracks conversation history for context

### search_knowledge_base Tool

Function tool registered with the agent that:
- Generates query embeddings using OpenAI
- Searches using PGVector cosine similarity
- Returns top-k most relevant chunks
- Formats results with source citations

Example tool definition:
```python
async def search_knowledge_base(
    _ctx: RunContext[None],
    query: str,
    limit: int = 5
) -> str:
    """Search the knowledge base using semantic similarity."""
    # Generate embedding for query
    # Search PostgreSQL with PGVector
    # Format and return results
```

### Database Schema

- `documents`: Stores original documents with metadata
  - `id`, `title`, `source`, `content`, `metadata`, `created_at`, `updated_at`

- `chunks`: Stores text chunks with vector embeddings
  - `id`, `document_id`, `content`, `embedding` (vector(1536)), `chunk_index`, `metadata`, `token_count`

- `match_chunks()`: PostgreSQL function for vector similarity search
  - Uses cosine similarity (`1 - (embedding <=> query_embedding)`)
  - Returns chunks with similarity scores above threshold

## Performance Optimization

### Database Connection Pooling
```python
db_pool = await asyncpg.create_pool(
    DATABASE_URL,
    min_size=2,
    max_size=10,
    command_timeout=60
)
```

### Embedding Cache (Available but Not Yet Enabled)
The embedder module includes an `EmbeddingCache` class, but currently a new embedder is instantiated per query so the cache doesn't persist. To enable caching, the embedder should be instantiated once at module level in `agent.py`.

### Streaming Responses
Token-by-token streaming provides immediate feedback to users while the LLM generates responses:
```python
async with agent.run_stream(user_input, message_history=history) as result:
    async for text in result.stream_text(delta=False):
        print(f"\rAssistant: {text}", end="", flush=True)
```

## Technology Choices

### Why OpenAI for Embeddings and LLM

**Embeddings: `text-embedding-3-small`**
- **Cost-effective**: $0.02 per 1M tokens - among the cheapest hosted embedding options
- **Quality**: Strong semantic understanding with 1536 dimensions, balancing accuracy and storage
- **Simplicity**: Single API for both embeddings and LLM reduces integration complexity
- **Maturity**: Well-documented, stable API with predictable behavior

**LLM: `gpt-4o-mini`**
- **Speed**: Low latency (~500ms first token) suitable for interactive CLI
- **Cost**: $0.15/1M input, $0.60/1M output - 10-20x cheaper than GPT-4o
- **Capability**: Strong instruction-following and grounding for RAG use cases
- **Streaming**: Native streaming support for responsive user experience

**Alternatives Considered:**
| Provider | Embedding | LLM | Trade-off |
|----------|-----------|-----|-----------|
| Cohere | embed-v3 | command-r | Better multilingual, higher latency |
| Anthropic | - | Claude 3 Haiku | No embeddings API, would need mixed providers |
| Google | gecko | Gemini Flash | Competitive pricing, less mature tooling |

OpenAI was chosen for this POC due to unified API, extensive documentation, and the ability to quickly swap models (e.g., upgrade to `gpt-4o` for complex queries).

### Why PostgreSQL with PGVector

- **Familiarity**: Standard SQL interface, widely understood by developers
- **Managed options**: Supabase, Neon, and others offer free tiers with PGVector pre-installed
- **Hybrid queries**: Combine vector similarity with metadata filtering in single queries
- **ACID compliance**: Transactional guarantees for document ingestion
- **Cost**: Free tier databases sufficient for POC scale (5-10 docs, ~150 chunks)

**Alternatives Considered:**
- **Pinecone/Weaviate**: Purpose-built vector DBs with better scale, but added infrastructure complexity
- **ChromaDB**: Simpler local setup, but lacks production-grade persistence
- **Qdrant**: Excellent performance, but requires separate service management

### Why PydanticAI

- **Structured output**: Native support for `output_type` ensures responses match `RAGResponse` schema
- **Tool integration**: Clean decorator-based tool definition (`@agent.tool`)
- **Streaming**: Built-in streaming with structured output via `stream_output()`
- **Type safety**: Full Pydantic validation for inputs, outputs, and tool arguments

## Reliability Improvements

The current POC prioritizes simplicity. For production use, the following reliability patterns should be implemented:

### Timeouts

```python
# API client timeouts
from openai import AsyncOpenAI
client = AsyncOpenAI(
    timeout=httpx.Timeout(30.0, connect=5.0),  # 30s total, 5s connect
)

# Database query timeouts (already implemented)
db_pool = await asyncpg.create_pool(
    DATABASE_URL,
    command_timeout=60  # 60s query timeout
)

# Per-request timeout for RAG pipeline
async with asyncio.timeout(45):  # 45s total for search + LLM
    response = await agent.run(query)
```

### Retries with Exponential Backoff

```python
from tenacity import retry, stop_after_attempt, wait_exponential

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=retry_if_exception_type((RateLimitError, APIConnectionError))
)
async def generate_embedding(text: str) -> list[float]:
    return await client.embeddings.create(input=text, model=EMBEDDING_MODEL)
```

### Rate Limiting

```python
from aiolimiter import AsyncLimiter

# OpenAI rate limits: 3,500 RPM for embeddings, 500 RPM for chat
embedding_limiter = AsyncLimiter(50, 1.0)  # 50 req/sec max
llm_limiter = AsyncLimiter(8, 1.0)         # 8 req/sec max

async def rate_limited_embedding(text: str):
    async with embedding_limiter:
        return await generate_embedding(text)
```

### Circuit Breaker

```python
from circuitbreaker import circuit

@circuit(failure_threshold=5, recovery_timeout=30)
async def search_knowledge_base(query: str):
    # If 5 failures occur, circuit opens for 30s
    # Prevents cascading failures during outages
    ...
```

### Health Checks

The CLI already performs database health checks on startup. Additional checks should include:
- OpenAI API reachability before accepting queries
- Embedding dimension validation against stored vectors
- Connection pool exhaustion monitoring

## Quality Evaluation

### Retrieval Quality Metrics

**Offline Evaluation (test dataset required):**

| Metric | Description | Target |
|--------|-------------|--------|
| **Recall@k** | % of relevant chunks in top-k results | > 80% at k=5 |
| **MRR** | Mean Reciprocal Rank of first relevant result | > 0.7 |
| **NDCG** | Normalized Discounted Cumulative Gain | > 0.75 |

```python
# Example evaluation script
def evaluate_retrieval(test_queries: list[dict]):
    results = []
    for q in test_queries:
        retrieved = search_knowledge_base(q["query"], limit=5)
        relevant = q["expected_chunk_ids"]
        recall = len(set(retrieved) & set(relevant)) / len(relevant)
        results.append({"query": q["query"], "recall@5": recall})
    return pd.DataFrame(results)
```

### Answer Quality Metrics

**Automated Metrics:**
- **Groundedness**: % of claims in answer traceable to retrieved chunks (LLM-as-judge)
- **Relevance**: Does the answer address the query? (semantic similarity score)
- **Citation accuracy**: Do source references match actual retrieved content?

**LLM-as-Judge Evaluation:**
```python
GROUNDING_PROMPT = """
Given the retrieved context and the generated answer, evaluate:
1. Is every claim in the answer supported by the context? (1-5)
2. Are sources cited correctly? (yes/no)
3. Is any information hallucinated? (yes/no, with examples)

Context: {context}
Answer: {answer}
"""
```

### User Feedback Collection

For production, implement:
- Thumbs up/down on responses
- "Was this helpful?" prompt after answers
- Log queries with no relevant chunks found (retrieval failures)
- Track follow-up questions (indicates incomplete first answer)

### Evaluation Cadence

| Check | Frequency | Method |
|-------|-----------|--------|
| Retrieval regression | Per release | Automated test suite |
| Groundedness sampling | Weekly | LLM-judge on 50 random queries |
| User satisfaction | Ongoing | Feedback aggregation |

## Cost Optimization

### Current Cost Structure (POC)

| Component | Model | Cost | Notes |
|-----------|-------|------|-------|
| Embeddings | text-embedding-3-small | $0.02/1M tokens | ~$0.001 per doc ingestion |
| LLM | gpt-4o-mini | $0.15/$0.60 per 1M tokens | ~$0.002 per query |
| Database | Supabase Free | $0 | 500MB storage, sufficient for POC |

**Estimated monthly cost for 5-10 docs, 100 queries/day: < $5**

### Cost Reduction Strategies

#### 1. Embedding Optimization

Embeddings are generated for every user query to perform vector similarity search. By caching these embeddings, repeated or similar questions avoid redundant API calls. The current implementation creates a new embedder per request, so the cache doesn't persist—fixing this requires instantiating the embedder once at module level. For further optimization, a two-stage retrieval approach can use a cheaper embedding model for initial candidate retrieval, then a higher-quality model only for re-ranking the top results.

```python
# Cache embeddings for repeated queries
# Requires instantiating embedder at module level (not per-request)

# Use smaller embedding model for initial retrieval, re-rank with larger
FAST_EMBED = "text-embedding-3-small"   # 1536 dims, $0.02/1M
RERANK_EMBED = "text-embedding-3-large"  # 3072 dims, $0.13/1M (use sparingly)
```

#### 2. LLM Cost Control

LLM costs scale directly with token count—both input (retrieved context + conversation history) and output (generated response). Setting hard limits on context size prevents runaway costs from large retrievals, while capping output length avoids verbose responses that users didn't ask for. For mixed workloads, routing simple factual lookups to cheaper models while reserving expensive models for complex reasoning queries can reduce average cost by 50-80% without sacrificing quality where it matters.

```python
# Implement token budgets
MAX_CONTEXT_TOKENS = 2000   # Limit retrieved chunk size
MAX_OUTPUT_TOKENS = 500     # Cap response length

# Use cheaper model for simple queries, upgrade for complex
def select_model(query: str) -> str:
    if is_simple_lookup(query):
        return "gpt-4o-mini"      # $0.15/1M input
    return "gpt-4o"               # $2.50/1M input (10x cost, better reasoning)
```

#### 3. Caching Layers

Beyond embedding caches, full response caching eliminates all API costs for repeated queries. Exact-match caching (hash the query, return cached response) handles identical questions. Semantic caching goes further—if a new query's embedding is >95% similar to a cached query, return the cached answer. This works well for FAQs and common variations like "What is X?" vs "Tell me about X". Cache invalidation should occur when underlying documents change.

```python
# Response cache for identical queries
from functools import lru_cache

@lru_cache(maxsize=1000)
def get_cached_response(query_hash: str) -> str | None:
    # Check Redis/DB for recent identical query
    ...

# Semantic cache: similar queries return cached answers
# Use embedding similarity > 0.95 as cache hit threshold
```

#### 4. Batch Processing

API calls have fixed overhead (network latency, request parsing) regardless of payload size. Batching multiple embeddings into a single request amortizes this overhead and often qualifies for better rate limits. OpenAI's embedding API accepts up to 2048 inputs per request. The current ingestion pipeline already batches in groups of 100—this is primarily relevant for bulk operations, not real-time queries.

```python
# Batch embedding requests during ingestion
# OpenAI supports up to 2048 embeddings per request
chunks_batch = chunks[i:i+100]
embeddings = await client.embeddings.create(
    input=[c.content for c in chunks_batch],
    model=EMBEDDING_MODEL
)
# Reduces overhead vs. individual requests
```

#### 5. Self-Hosted Migration Path

At high query volumes, the per-token pricing model of hosted APIs becomes expensive compared to running your own infrastructure. Self-hosted embedding models (like `all-MiniLM-L6-v2` or `bge-base`) run on a single GPU and can process thousands of queries per second at fixed infrastructure cost. Similarly, quantized open-weight LLMs (Llama 3.1 8B, Mistral 7B) can match GPT-4o-mini quality for many RAG tasks. The break-even point depends on query volume, latency requirements, and ops capacity—typically worthwhile above 5-10k queries/day.

For high-volume production (>10k queries/day), consider:

| Component | Self-Hosted Option | Break-even |
|-----------|-------------------|------------|
| Embeddings | sentence-transformers (GPU) | ~5k queries/day |
| LLM | Llama 3.1 8B / Mistral 7B | ~2k queries/day |
| Vector DB | Self-hosted Postgres | 10GB+ storage |

```python
# Example: local embedding fallback
from sentence_transformers import SentenceTransformer

local_model = SentenceTransformer('all-MiniLM-L6-v2')

def get_embedding(text: str, use_local: bool = False):
    if use_local:
        return local_model.encode(text).tolist()
    return openai_embedding(text)
```

### Cost Monitoring

```python
# Track costs per query
import tiktoken

def estimate_query_cost(query: str, context: str, response: str) -> float:
    enc = tiktoken.encoding_for_model("gpt-4o-mini")
    input_tokens = len(enc.encode(query + context))
    output_tokens = len(enc.encode(response))
    return (input_tokens * 0.15 + output_tokens * 0.60) / 1_000_000
```

Log and alert on:
- Daily/weekly spend vs. budget
- Cost per query trending upward
- Unusual query volumes (potential abuse)

## Docker Deployment

### Using Docker Compose

```bash
# Build all services
docker-compose build

# Ingest documents
docker-compose --profile ingestion up ingestion

# Connect to the RAG Agent
docker-compose run --rm rag-agent

```

## Project Structure

```
rag-agent/
├── src/
│   └── rag_agent/
│       ├── cli.py               # Enhanced CLI with colors and features
│       ├── agent.py             # RAG Agent with PydanticAI and tool definition
│       ├── ingestion/
│       │   ├── ingest.py        # Document ingestion pipeline
│       │   ├── embedder.py      # Embedding generation with caching
│       │   └── chunker.py       # Document chunking logic
│       ├── utils/
│       │   ├── providers.py     # OpenAI model/client configuration
│       │   ├── db_utils.py      # Database connection pooling
│       │   └── models.py        # Pydantic models for config
│       └── sql/
│           └── schema.sql       # PostgreSQL schema with PGVector
├── documents/                   # Documents for ingestion
├── pyproject.toml               # Project dependencies
├── docker-compose.yml           # Docker services configuration
├── Dockerfile                   # Container build instructions
├── .env.example                 # Environment variables template
└── README.md                    # This file
```