# AGENTS.md

Guidelines for coding agents working in this repository.

## Project overview

This is a local Python project in `/home/kunal/PycharmProjects/test` for a CPU-only inventory agent over a SQLite database (`Item` table and companion reporting tables and views). It has three main parts:
1. SQLite database and shared services (`app/db.py`, `app/schemas.py`, `app/services/item_service.py`, `app/services/embedding_service.py`, `app/services/sql_rag_service.py`)
2. FastAPI REST API (`app/api.py`)
3. Local LLM tool calling, retrieval, and guarded Text-to-SQL (`tool_service.py`, `app/agent.py`, `models/*.gguf`)

All dependencies, weights, and database files live inside this folder (`.venv/`, `models/`, `data/`) without global installs.

## Architecture and code reuse rules

* Keep all SQL queries, stock validation, and business rules in `app/services/` (for example, `app/services/item_service.py` and `app/services/sql_rag_service.py`).
* Keep FastAPI routes (`app/api.py`), MCP tools, tool-calling agents (`app/agent.py`), and retrieval helpers as thin wrappers over `app/services/`. Do not duplicate SQL or business rules across layers.
* Reuse Pydantic models (`Item`, `ItemCreate`, `ItemUpdate`, `QtyAdjustRequest`, `StationSummary`, `SemanticItemMatch`, `SqlQueryResult`) and domain exceptions (`ItemNotFoundError`, `ItemAlreadyExistsError`, `InsufficientStockError`, `SqlGuardError`) from `app/schemas.py`.
* Preserve exact table and column names in `app/db.py`. The `Item` table must keep `ItemCode` (primary key), `ItemDesc`, `qty` (`>= 0`), and `station_code`. The default database path is `data/inventory.db` and can be overridden via `INVENTORY_DB_PATH`. Always use a temporary database path in tests.
* Keep clear `operation_id` values and concise docstrings on all FastAPI routes and service functions so they map directly to MCP tools and LLM tool schemas.

## CPU performance settings

This machine runs on CPU only (Intel Core i5-10310U, 4 physical cores and 8 logical threads, AVX2 and FMA, 16 GB RAM, Python 3.14 `.venv`).

* The default chat and SQL model is `models/qwen2.5-3b-instruct-q4_k_m.gguf` (`Q4_K_M`, non-thinking instruct weights). It falls back to `models/qwen2.5-1.5b-instruct-q4_k_m.gguf` if absent and can be overridden with `INVENTORY_MODEL_PATH`. See `docs/model-upgrade.md` for the 1.5B versus 3B benchmark (77.3% versus 100.0% on the 22-case evaluation suite).
* The default embedding model is `models/bge-small-en-v1.5-q8_0.gguf`, overridable via `INVENTORY_EMBED_MODEL_PATH`.
* Keep `n_threads=4`, `n_threads_batch=4`, and `flash_attn=False` in `llama-cpp-python`. Setting 8 threads or `flash_attn=True` on this CPU reduces throughput by 40 to 50 percent.
* Keep one `Llama` instance alive across requests and run `warmup()` once after registering tools.
* Prefer 1-hop `decide()` over 2-turn `run()` when callers only need structured tool execution output.

## Common commands

Always run commands through `.venv/bin/`:

```bash
# Initialize and inspect the seeded SQLite database
.venv/bin/python -m app.db

# Run the FastAPI REST and agent server (Swagger UI at http://127.0.0.1:8000/docs)
.venv/bin/uvicorn app.api:app --reload

# Run the interactive terminal chat (tool calling, /sql, /sqlfull, and /rag)
.venv/bin/python -m app.chat

# Run API, semantic search, and sqlglot guard tests
.venv/bin/python -m tests.test_api

# Run automated local LLM evaluation scripts
.venv/bin/python -m tests.eval_agent
.venv/bin/python -m tests.eval_sql_rag

# Run the standalone local tool-calling benchmark
.venv/bin/python test.py
```

## Git and verification conventions

* Run `.venv/bin/python -m tests.test_api` before committing changes to `app/`.
* Commit completed increments on `main`.
* Never commit `.venv/`, `models/*.gguf`, `data/*.db*`, or `.idea/`. All four are ignored in `.gitignore`.
