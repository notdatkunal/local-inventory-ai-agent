# Local inventory AI agent

This project runs a local Python inventory agent over a SQLite database (`Item`, `Station`, `Supplier`, `ItemSupplier`, and `v_inventory_overview`). It combines a FastAPI REST API, local tool calling with `llama-cpp-python` and Qwen2.5 GGUF weights, read-only retrieval with a master prompt, embedding-backed schema retrieval with `sqlglot` validation, and automated evaluation scripts. Everything runs on a laptop CPU with no GPU and no cloud API keys.

## What the project includes

* All SQL queries, multi-token search, and stock rules live in [`app/services/item_service.py`](app/services/item_service.py). FastAPI endpoints, local tool calling, retrieval, and future MCP servers call those functions directly.
* `llama-cpp-python` compiles with native AVX2 and FMA support and runs with `n_threads=4`, `n_threads_batch=4`, and `flash_attn=False`. The agent warms the KV cache prefix once at startup and renders 1-hop Markdown tables in Python so the model cannot alter numbers.
* Queries support station filters, quantity operators (`>`, `>=`, `<`, `<=`, `=`), multi-token and plural `ItemDesc` search (for example, `"hydraulic valve"`, `"steel bolts"`, and `"usb scanner"`), stock adjustments, and 3-turn ChatML memory.
* Argument grounding checks in `app/agent.py` block ungrounded filter values on greetings, complaints, and meta questions.
* Dynamic SQL mode (`mode="sql"`) embeds curated table and view definitions with `bge-small-en-v1.5` (about 12 ms per embedding on CPU), validates generated SQL through `sqlglot` (`SELECT` only, allowlisted objects, T-SQL `TOP` to `LIMIT` translation, `LIMIT <= 100`), executes on a read-only SQLite connection (`?mode=ro`), and supports an optional second synthesis pass (`/sqlfull`).
* Hybrid semantic search applies exact SQL filters first and ranks candidates by `bge-small-en-v1.5` cosine similarity. It is exposed at `GET /items/semantic-search` and runs as a fallback in `list_items` when keyword search finds zero rows (for example, `"fasteners for mounting"` returns `Stainless Steel Hex Bolt M8 Pack`).
* Automated evaluations pass 31 of 31 cases in [`tests/eval_agent.py`](tests/eval_agent.py) and 9 of 9 cases in [`tests/eval_sql_rag.py`](tests/eval_sql_rag.py) on `qwen2.5-3b-instruct-q4_k_m.gguf`.

## Architecture

```mermaid
flowchart TD
    DB["SQLite database (data/inventory.db)"]
    Schemas["Shared models and errors (app/schemas.py)"]
    Service["Core services (app/services/item_service.py, embedding_service.py, sql_rag_service.py)"]

    DB <--> Service
    Schemas --> Service

    Service --> REST["FastAPI REST API (app/api.py)"]
    Service --> ToolCall["Local tool calling (app/agent.py, mode=tool)"]
    Service --> RAG["Simple retrieval (app/agent.py, mode=rag)"]
    Service --> SQLMode["Dynamic schema retrieval SQL (app/agent.py, mode=sql)"]
    Service --> MCP["MCP server (planned)"]

    REST --> Clients["Swagger UI, curl, and web clients"]
    ToolCall --> LLM["Local Qwen2.5-3B GGUF (in-process)"]
    RAG --> LLM
    SQLMode --> LLM
    MCP --> ExtAI["External MCP clients"]
```

Additional documentation:
* [Architecture and comparison of retrieval, tool calling, and MCP](docs/architecture.md)
* [Model upgrade from Qwen2.5-1.5B to Qwen2.5-3B](docs/model-upgrade.md)
* [Read-only architecture for a 500-table Sybase database](docs/sybase-readonly-architecture.md)
* [Coding agent rules (`AGENTS.md`)](AGENTS.md)

## Quickstart

### 1. Clone the repository and create a virtual environment

```bash
git clone https://github.com/notdatkunal/local-inventory-ai-agent.git
cd local-inventory-ai-agent
python3 -m venv .venv
```

### 2. Install dependencies with native CPU flags

```bash
.venv/bin/pip install llama-cpp-python -C cmake.define.GGML_NATIVE=ON
.venv/bin/pip install -r requirements.txt
```

### 3. Download GGUF models into `models/`

Download the default chat and SQL model (`qwen2.5-3b-instruct-q4_k_m.gguf`, 1.95 GB) and the embedding model (`bge-small-en-v1.5-q8_0.gguf`, 35 MB):

```bash
mkdir -p models
curl -fL -o models/qwen2.5-3b-instruct-q4_k_m.gguf \
  https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf
curl -fL -o models/bge-small-en-v1.5-q8_0.gguf \
  https://huggingface.co/CompendiumLabs/bge-small-en-v1.5-gguf/resolve/main/bge-small-en-v1.5-q8_0.gguf
```

You can also place `qwen2.5-1.5b-instruct-q4_k_m.gguf` (1.04 GB) in `models/` as a smaller fallback, or override either path with `INVENTORY_MODEL_PATH` and `INVENTORY_EMBED_MODEL_PATH`.

### 4. Seed and inspect the SQLite database

```bash
.venv/bin/python -m app.db
```

This creates `data/inventory.db` with `Item`, `Station`, `Supplier`, `ItemSupplier`, `InternalAuditLog`, and `v_inventory_overview`, seeded with 12 items across `STN-BLR`, `STN-DEL`, `STN-MUM`, and `STN-HYD`.

## Running the project

### Quick commands

```bash
# 1. Start the interactive AI chat CLI (1-hop tables and 3-turn memory)
.venv/bin/python -m app.chat

# 2. Run the chat CLI with a specific GGUF model
INVENTORY_MODEL_PATH=models/qwen2.5-1.5b-instruct-q4_k_m.gguf .venv/bin/python -m app.chat

# 3. Start the FastAPI REST and agent server (Swagger UI at http://127.0.0.1:8000/docs)
.venv/bin/uvicorn app.api:app --reload

# 4. Run the standalone local tool-calling benchmark
.venv/bin/python test.py

# 5. Run the 31-case live tool-calling evaluation script
.venv/bin/python -m tests.eval_agent

# 6. Run the 9-case dynamic schema-retrieval SQL evaluation script
.venv/bin/python -m tests.eval_sql_rag
```

You can also invoke `InventoryAgent` directly from Python:

```python
from app.agent import InventoryAgent

agent = InventoryAgent()
res = agent.ask("Show me items from STN-BLR with qty above 10", mode="tool", fast=True)
print(res.answer)
```

### Interactive CLI examples

Start `.venv/bin/python -m app.chat` and try these prompts:
* `Show me items from STN-BLR with qty above 12`
* `only above 10` (carries `STN-BLR` from 3-turn memory)
* `find hydraulic valve`, `show me steel bolts`, or `show me fasteners for mounting` (triggers semantic fallback)
* `/sql Which items have qty below their reorder_level? Show ItemCode, qty, reorder_level, and supplier_name.`
* `/sqlfull Summarize the top 2 highest stock_value items and their suppliers.`
* `/rag Which item at STN-BLR is out of stock?`
* `/full Deduct 5 from ITM-101 and tell me the new quantity`
* `/reset` clears conversation memory

### FastAPI REST and agent endpoints

Start the server:

```bash
.venv/bin/uvicorn app.api:app --reload
```

Open Swagger UI at `http://127.0.0.1:8000/docs`, or send `curl` requests:

```bash
# REST item filters and station summary
curl "http://127.0.0.1:8000/items?station_code=STN-BLR&min_qty=10&min_qty_exclusive=true"
curl "http://127.0.0.1:8000/items?query=steel+bolts"
curl http://127.0.0.1:8000/stations/summary

# Hybrid semantic search
curl "http://127.0.0.1:8000/items/semantic-search?query=fasteners+for+mounting&top_k=3"

# Guarded read-only SQL (sqlglot allowlist and ?mode=ro)
curl -X POST http://127.0.0.1:8000/sql/query \
  -H "Content-Type: application/json" \
  -d '{"sql": "SELECT region, SUM(stock_value) AS total_value FROM v_inventory_overview GROUP BY region"}'

# Agent endpoint (mode is "tool", "rag", or "sql")
curl -X POST http://127.0.0.1:8000/agent/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the total stock_value per region?", "mode": "sql", "fast": true}'
```

### Tests and evaluations

```bash
# Run API, semantic search, and sqlglot guard tests against a temporary database
.venv/bin/python -m tests.test_api

# Run the 31-case live tool-calling evaluation script
.venv/bin/python -m tests.eval_agent

# Compare against the 1.5B model
.venv/bin/python -m tests.eval_agent --model models/qwen2.5-1.5b-instruct-q4_k_m.gguf

# Run the 9-case dynamic schema-retrieval SQL evaluation script
.venv/bin/python -m tests.eval_sql_rag
```

## Benchmarks on Intel i5-10310U

Measured on CPU only (Intel Core i5-10310U, 4 physical cores, 16 GB RAM, `n_threads=4`, `n_threads_batch=4`, `flash_attn=False`):

| Model (`Q4_K_M`) | File size | Evaluation accuracy | Average latency (1-hop fast mode) |
| :--- | :---: | :---: | :---: |
| `qwen2.5-1.5b-instruct-q4_k_m.gguf` | 1.04 GB | 17 / 22 (77.3%) | 2,064 ms |
| `qwen2.5-3b-instruct-q4_k_m.gguf` (default) | 1.95 GB | 31 / 31 (100.0%) | 3,620 ms |

In `mode="sql"`, `qwen2.5-3b-instruct-q4_k_m.gguf` scored 9 of 9 (100.0%) in `tests/eval_sql_rag.py` with an average latency of 8,231 ms and warm single-hop queries between 2.3 and 3.8 seconds. See [`docs/model-upgrade.md`](docs/model-upgrade.md) for the full comparison.

## Project structure

```text
├── app/
│   ├── db.py                     # SQLite schema (Item, Station, Supplier, ItemSupplier, v_inventory_overview)
│   ├── schemas.py                # Shared Pydantic models and domain exceptions
│   ├── services/
│   │   ├── item_service.py       # SQL queries, multi-token search, and stock rules
│   │   ├── embedding_service.py  # Local bge-small-en-v1.5 embedder and hybrid semantic search
│   │   └── sql_rag_service.py    # Schema catalog, sqlglot AST guard, and read-only SQL executor
│   ├── api.py                    # FastAPI REST, /items/semantic-search, /sql/query, and /agent/ask
│   ├── agent.py                  # Tool calling, simple retrieval, dynamic SQL mode, and grounding guards
│   └── chat.py                   # Interactive terminal CLI (/sql, /sqlfull, /rag, /full, /reset)
├── tool_service.py               # CPU-tuned llama-cpp-python wrapper and KV prefix warmup
├── tests/
│   ├── test_api.py               # REST API, semantic search, sqlglot guard, and service tests
│   ├── eval_agent.py             # 31-case live tool-calling evaluation script
│   └── eval_sql_rag.py           # 9-case dynamic schema-retrieval SQL evaluation script
├── docs/
│   ├── architecture.md                 # Shared service architecture and comparison of AI patterns
│   ├── model-upgrade.md                # 1.5B versus 3B benchmark and upgrade record
│   └── sybase-readonly-architecture.md # 500-table Sybase read-only design and risks
├── AGENTS.md                     # Coding agent rules and CPU tuning settings
└── requirements.txt
```
