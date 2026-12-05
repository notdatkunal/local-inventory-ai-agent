# Local Inventory AI Agent (CPU-Only)

A self-contained local Python AI agent service over a SQLite inventory database (`Item` table) combining **FastAPI REST**, **local LLM tool calling** (`llama-cpp-python` + Qwen2.5 GGUF), **Simple RAG with a master prompt**, a **deterministic runtime harness**, and a **31-case automated eval suite**—running 100% locally on a standard laptop CPU (no GPU, no cloud API keys).

---

## Highlights

* **Single Source of Truth:** All SQL queries, multi-token/plural search, and stock validation live in [`app/services/item_service.py`](app/services/item_service.py) and are reused directly by FastAPI REST, local tool calling, Simple RAG, and future MCP layers.
* **Fast CPU Tool Calling:** Uses `llama-cpp-python` compiled with native AVX2/FMA, tuned for physical CPU cores (`n_threads=4`, `n_threads_batch=4`, `flash_attn=False`), with KV-cache prefix warmup and 1-hop deterministic Markdown table rendering (zero hallucinated numbers).
* **Natural-Language Querying:** Supports station + quantity filtering (`>`, `>=`, `<`, `<=`, `=`), multi-token & plural-tolerant `ItemDesc` searches (e.g., `"hydraulic valve"`, `"steel bolts"`, `"usb scanner"`), stock mutations, and 3-turn rolling native ChatML memory (`"Show all items at STN-BLR"` → `"only above 12"`).
* **Deterministic Runtime Harness:** Argument grounding guardrails prevent small-model hallucinations on casual/feedback turns (`"wait it looks inaccurate"` → no tool call).
* **Verified by Automated Evals:** **31/31 (100.0%)** on typed tool calling ([`tests/eval_agent.py`](tests/eval_agent.py)) and **9/9 (100.0%)** on Dynamic Schema-RAG SQL + `sqlglot` guardrails + BGE semantic fallback ([`tests/eval_sql_rag.py`](tests/eval_sql_rag.py)).
* **Dynamic Schema-RAG + Guarded Read-Only SQL (`mode="sql"`):** Uses local `bge-small-en-v1.5` GGUF embeddings (~12 ms/embed on CPU) to retrieve curated DDL/view cards (`v_inventory_overview`, `Item`, `Station`, `Supplier`, `ItemSupplier`), validates generated SQL via **`sqlglot`** AST checks (`SELECT`-only, allowlisted tables/views, T-SQL `TOP` → `LIMIT` transpilation, `LIMIT <= 100`), executes on a `?mode=ro` SQLite connection, and supports optional LLM synthesis (`/sqlfull`).
* **Hybrid Semantic Search:** Exact SQL filters combined with `bge-small-en-v1.5` cosine ranking (`GET /items/semantic-search` and automatic fallback in `list_items`, e.g. `"fasteners for mounting"` → `Stainless Steel Hex Bolt M8 Pack`).

---

## Architecture

```mermaid
flowchart TD
    DB["SQLite DB (data/inventory.db - Item table)"]
    Schemas["Shared Models & Errors (app/schemas.py)"]
    Service["Single Source of Truth (app/services/item_service.py)"]

    DB <--> Service
    Schemas --> Service

    Service --> REST["FastAPI REST API (app/api.py)"]
    Service --> ToolCall["Local Tool Calling (app/agent.py - mode=tool)"]
    Service --> RAG["Simple RAG Retriever (app/agent.py - mode=rag)"]
    Service --> MCP["MCP Server (future layer)"]

    REST --> Clients["Swagger UI / curl / Web Clients"]
    ToolCall --> LLM["Local Qwen2.5-3B GGUF (in-process)"]
    RAG --> LLM
    MCP --> ExtAI["External MCP Clients"]
```

Deep-dive docs:
* [Architecture & RAG vs Tool Calling vs MCP](docs/architecture.md)
* [Model Upgrade Decision (Qwen2.5-1.5B → Qwen2.5-3B)](docs/model-upgrade.md)
* [Production Read-Only Sybase Architecture & Guardrails (500+ Tables)](docs/sybase-readonly-architecture.md)
* [Agent Guidelines (`AGENTS.md`)](AGENTS.md)

---

## Quickstart

### 1. Clone & create a virtual environment
```bash
git clone https://github.com/notdatkunal/local-inventory-ai-agent.git
cd local-inventory-ai-agent
python3 -m venv .venv
```

### 2. Install dependencies (with native CPU AVX2/FMA build for `llama-cpp-python`)
```bash
.venv/bin/pip install llama-cpp-python -C cmake.define.GGML_NATIVE=ON
.venv/bin/pip install -r requirements.txt
```

### 3. Download GGUF models into `models/`
Default chat/tool/SQL model (**Qwen2.5-3B-Instruct Q4_K_M**, ~1.95 GB) + local embedding model (**bge-small-en-v1.5 Q8_0**, ~35 MB):
```bash
mkdir -p models
curl -fL -o models/qwen2.5-3b-instruct-q4_k_m.gguf \
  https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf
curl -fL -o models/bge-small-en-v1.5-q8_0.gguf \
  https://huggingface.co/CompendiumLabs/bge-small-en-v1.5-gguf/resolve/main/bge-small-en-v1.5-q8_0.gguf
```
*(Optional lighter fallback: `qwen2.5-1.5b-instruct-q4_k_m.gguf`, ~1.04 GB; override via `INVENTORY_MODEL_PATH` / `INVENTORY_EMBED_MODEL_PATH`.)*

### 4. Seed & inspect the SQLite database
```bash
.venv/bin/python -m app.db
```
Creates `data/inventory.db` with the `Item` table (`ItemCode`, `ItemDesc`, `qty`, `station_code`) and 12 sample rows across `STN-BLR`, `STN-DEL`, `STN-MUM`, and `STN-HYD`.

---

## Running the Project

### Quick Commands (Run the Agent)
```bash
# 1. Start the interactive AI Agent CLI (recommended — fast 1-hop + 3-turn memory)
.venv/bin/python -m app.chat

# 2. Run the AI Agent with a specific GGUF model (e.g. 1.5B instead of default 3B)
INVENTORY_MODEL_PATH=models/qwen2.5-1.5b-instruct-q4_k_m.gguf .venv/bin/python -m app.chat

# 3. Start the FastAPI REST + AI Agent HTTP server (Swagger UI at http://127.0.0.1:8000/docs)
.venv/bin/uvicorn app.api:app --reload

# 4. Run the standalone local tool-calling demo/benchmark
.venv/bin/python test.py

# 5. Run the 31-case automated live AI Agent eval harness
.venv/bin/python -m tests.eval_agent

# 6. Run the 9-case Dynamic Schema-RAG SQL + Guardrail + Semantic eval harness
.venv/bin/python -m tests.eval_sql_rag
```

Or invoke `InventoryAgent` directly from Python:
```python
from app.agent import InventoryAgent

agent = InventoryAgent()
res = agent.ask("Show me items from STN-BLR with qty above 10", mode="tool", fast=True)
print(res.answer)
```

### Interactive AI Chat CLI (`.venv/bin/python -m app.chat`)
Example session:
* `Show me items from STN-BLR with qty above 12`
* `only above 10` *(uses 3-turn memory)*
* `find hydraulic valve` / `show me steel bolts` / `show me fasteners for mounting` *(hybrid semantic fallback)*
* `/sql Which items have qty below their reorder_level? Show ItemCode, qty, reorder_level, and supplier_name.`
* `/sqlfull Summarize the top 2 highest stock_value items and their suppliers.`
* `/rag Which item at STN-BLR is out of stock?`
* `/full Deduct 5 from ITM-101 and tell me the new quantity`
* `/reset` to clear conversation memory

### FastAPI REST + AI Agent Server
```bash
.venv/bin/uvicorn app.api:app --reload
```
Open Swagger UI at **http://127.0.0.1:8000/docs**, or query directly:
```bash
# REST endpoints
curl "http://127.0.0.1:8000/items?station_code=STN-BLR&min_qty=10&min_qty_exclusive=true"
curl "http://127.0.0.1:8000/items?query=steel+bolts"
curl http://127.0.0.1:8000/stations/summary

# Hybrid semantic search (SQL filters + BGE embeddings)
curl "http://127.0.0.1:8000/items/semantic-search?query=fasteners+for+mounting&top_k=3"

# Guarded read-only SQL (sqlglot AST allowlist + ?mode=ro)
curl -X POST http://127.0.0.1:8000/sql/query \
  -H "Content-Type: application/json" \
  -d '{"sql": "SELECT region, SUM(stock_value) AS total_value FROM v_inventory_overview GROUP BY region"}'

# Local AI Agent endpoint (mode: "tool", "rag", or "sql")
curl -X POST http://127.0.0.1:8000/agent/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the total stock_value per region?", "mode": "sql", "fast": true}'
```

### Tests & Automated LLM Eval Harness
```bash
# Fast API & shared service-layer tests (uses isolated temp DB)
.venv/bin/python -m tests.test_api

# 31-case live LLM eval scorecard (Use Case 1, ItemDesc search, multi-turn memory, restraint)
.venv/bin/python -m tests.eval_agent

# Compare against another GGUF model
.venv/bin/python -m tests.eval_agent --model models/qwen2.5-1.5b-instruct-q4_k_m.gguf
```

---

## Benchmarks (CPU-Only: Intel i5-10310U, 4 Physical Cores, 16 GB RAM)

| Model (`Q4_K_M`) | Size | Eval Accuracy | Avg Latency (1-hop fast) |
| :--- | :---: | :---: | :---: |
| `qwen2.5-1.5b-instruct-q4_k_m.gguf` | 1.04 GB | 17 / 22 (77.3%) | 2,064 ms |
| `qwen2.5-3b-instruct-q4_k_m.gguf` *(default)* | 1.95 GB | **31 / 31 (100.0%)** | 3,620 ms |

*(See [`docs/model-upgrade.md`](docs/model-upgrade.md) for the detailed breakdown.)*

---

## Project Structure

```text
├── app/
│   ├── db.py                     # SQLite schema (Item, Station, Supplier, ItemSupplier, v_inventory_overview)
│   ├── schemas.py                # Shared Pydantic models & domain exceptions
│   ├── services/
│   │   ├── item_service.py       # Single source of truth (SQL, search, stock rules)
│   │   ├── embedding_service.py  # Local bge-small-en-v1.5 embedder + hybrid semantic search
│   │   └── sql_rag_service.py    # Schema-RAG DDL catalog + sqlglot AST guard + ?mode=ro executor
│   ├── api.py                    # Thin FastAPI REST + /items/semantic-search + /sql/query + /agent/ask
│   ├── agent.py                  # Tool calling, Simple RAG, Dynamic Schema-RAG SQL, grounding guards
│   └── chat.py                   # Interactive terminal CLI (/sql, /sqlfull, /rag, /full, /reset)
├── tool_service.py               # CPU-tuned llama-cpp-python wrapper + KV warmup
├── tests/
│   ├── test_api.py               # REST API, semantic search, sqlglot guard, and service-layer tests
│   ├── eval_agent.py             # 31-case automated live LLM eval harness
│   └── eval_sql_rag.py           # 9-case Dynamic Schema-RAG SQL + guardrail + semantic eval harness
├── docs/
│   ├── architecture.md               # Reuse architecture & RAG vs Tool Calling vs MCP
│   ├── model-upgrade.md              # 1.5B → 3B benchmark & decision record
│   └── sybase-readonly-architecture.md # 500-table live Sybase read-only design & guardrails
├── AGENTS.md                     # Coding agent rules & tuning constraints
└── requirements.txt
```
