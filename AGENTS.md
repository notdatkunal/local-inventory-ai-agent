# AGENTS.md

Guidelines for coding agents working in this repository.

## Project Overview

Self-contained local Python project (`/home/kunal/PycharmProjects/test`) for building a fast, CPU-friendly AI agent service over a SQLite inventory database (`Item` table), combining:
1. **SQLite + Shared Service Layer** (`app/db.py`, `app/schemas.py`, `app/services/item_service.py`)
2. **FastAPI REST API** (`app/api.py`)
3. **Local LLM Tool Calling, MCP, and Simple RAG** (`tool_service.py`, `models/*.gguf`)

Everything lives inside this folder (`.venv/`, `models/`, `data/`) with no global installs required.

## Architecture & Code Reuse Rules

- **Single Source of Truth (`app/services/`):** All SQL queries, stock validation, and business rules MUST live in `app/services/` (e.g., `app/services/item_service.py`).
- **Thin Interface Layers:** FastAPI endpoints (`app/api.py`), MCP tools, tool-calling agents, and RAG loaders must be thin wrappers that call `app/services/*` directly—never duplicate SQL or business logic across REST, MCP, and agent code.
- **Shared Schemas & Errors (`app/schemas.py`):** Reuse Pydantic models (`Item`, `ItemCreate`, `ItemUpdate`, `QtyAdjustRequest`, `StationSummary`) and domain exceptions (`ItemNotFoundError`, `ItemAlreadyExistsError`, `InsufficientStockError`) across all layers.
- **Database Schema (`app/db.py`):** Preserve exact table/column names:
  - Table `Item`: `ItemCode` (PK), `ItemDesc`, `qty` (`>= 0`), `station_code`.
  - Default DB path is `data/inventory.db`, overridable via `INVENTORY_DB_PATH` (always use a temp DB path in tests).
- **OpenAPI / MCP Readiness:** Keep clear `operation_id`s and concise docstrings on all FastAPI routes and service functions so they map cleanly to MCP tools and LLM tool schemas.

## Local LLM Performance Rules (CPU-Only)

This machine runs **CPU-only** (Intel Core i5-10310U, 4 physical cores / 8 threads, AVX2 + FMA, 16 GB RAM, Python 3.14 `.venv`).
- Default model: `models/qwen2.5-3b-instruct-q4_k_m.gguf` (`Q4_K_M`, non-thinking instruct model; falls back to `qwen2.5-1.5b-instruct-q4_k_m.gguf` if absent, overridable via `INVENTORY_MODEL_PATH`). See `docs/model-upgrade.md` for the 1.5B vs 3B benchmark rationale (77.3% → 100.0% on the 22-case eval suite).
- **Mandatory `llama-cpp-python` tuning:** Keep `n_threads=4`, `n_threads_batch=4`, and `flash_attn=False`. Using 8 threads (SMT) or `flash_attn=True` on this CPU drops throughput by ~40–50%.
- **Latency:** Keep one `Llama` instance alive across requests and run KV-cache prefix warmup (`warmup()`) once after registering tools.
- Prefer single-hop `decide()` over 2-turn `run()` when callers only need structured tool execution output.

## Common Commands

Always use the project virtualenv (`.venv/bin/...`):

```bash
# Initialize / inspect seeded SQLite database
.venv/bin/python -m app.db

# Run FastAPI REST + AI Agent server (Swagger UI at http://127.0.0.1:8000/docs)
.venv/bin/uvicorn app.api:app --reload

# Run interactive terminal AI chat over SQLite Item DB (Tool Calling + Simple RAG)
.venv/bin/python -m app.chat

# Run API & shared service-layer tests
.venv/bin/python -m tests.test_api

# Run automated local LLM eval harnesses
.venv/bin/python -m tests.eval_agent
.venv/bin/python -m tests.eval_sql_rag

# Run local LLM tool-calling benchmark
.venv/bin/python test.py
```

## Git & Verification Conventions

- Run `.venv/bin/python -m tests.test_api` before committing changes to `app/`.
- Commit completed increments cleanly on `main`.
- Never commit `.venv/`, `models/*.gguf`, `data/*.db*`, or `.idea/` (all ignored via `.gitignore`).
