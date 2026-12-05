# Reusing business logic across REST, tool calling, MCP, and retrieval

This document explains how this project avoids duplicating SQL and business logic across FastAPI REST, local tool calling, simple retrieval, dynamic schema-retrieval SQL, and MCP (Model Context Protocol). It also compares when to use each pattern.

## 1. Shared service layer

Writing SQL queries or stock validation inside FastAPI routes couples business logic to HTTP. In this repository, all core operations live in [`app/services/item_service.py`](../app/services/item_service.py), [`app/services/embedding_service.py`](../app/services/embedding_service.py), and [`app/services/sql_rag_service.py`](../app/services/sql_rag_service.py). Every interface layer is a thin wrapper over those modules.

```mermaid
flowchart TD
    DB["SQLite database (data/inventory.db)"]
    Schemas["Shared models and errors (app/schemas.py)"]
    Service["Core services (app/services/)"]

    DB <--> Service
    Schemas --> Service

    Service --> REST["FastAPI REST API (app/api.py)"]
    Service --> ToolCall["Local tool calling (app/agent.py, mode=tool)"]
    Service --> RAG["Simple retrieval (app/agent.py, mode=rag)"]
    Service --> SQLMode["Dynamic schema retrieval SQL (app/agent.py, mode=sql)"]
    Service --> MCP["MCP server (planned)"]

    REST --> Clients["Web clients, curl, and Swagger UI"]
    ToolCall --> LLM["Local Qwen2.5-3B (in-process)"]
    RAG --> LLM
    SQLMode --> LLM
    MCP --> ExtAI["External MCP clients (Cursor, Claude, other agents)"]
```

### Layer mapping

| Layer | File | Responsibility |
| :--- | :--- | :--- |
| Database | [`app/db.py`](../app/db.py) | Manages read-write and read-only SQLite connections, creates tables and `v_inventory_overview`, and seeds sample rows. |
| Schemas and errors | [`app/schemas.py`](../app/schemas.py) | Defines shared Pydantic models (`Item`, `ItemCreate`, `ItemUpdate`, `QtyAdjustRequest`, `StationSummary`, `SemanticItemMatch`, `SqlQueryResult`, `AgentAskRequest`, `AgentAskResponse`) and domain exceptions (`ItemNotFoundError`, `ItemAlreadyExistsError`, `InsufficientStockError`, `SqlGuardError`). |
| Service layer | [`app/services/item_service.py`](../app/services/item_service.py) | Owns SQL queries, multi-token search, stock-floor validation (`qty >= 0`), and station summaries. |
| Embedding and SQL services | [`app/services/embedding_service.py`](../app/services/embedding_service.py), [`app/services/sql_rag_service.py`](../app/services/sql_rag_service.py) | Runs local `bge-small-en-v1.5` embeddings for hybrid semantic search and schema retrieval, validates SQL with `sqlglot`, and executes read-only queries. |
| REST API | [`app/api.py`](../app/api.py) | Maps HTTP requests and status codes to `app/services/` calls and exposes `POST /agent/ask`. Explicit `operation_id` values also allow mounting with `FastMCP.from_fastapi(app)`. |
| AI agent | [`app/agent.py`](../app/agent.py) | Exposes `item_service` functions as LLM tools (`mode="tool"`), injects retrieved rows into a master prompt (`mode="rag"`), and runs guarded Text-to-SQL (`mode="sql"`) through [`tool_service.py`](../tool_service.py). |
| Interactive CLI | [`app/chat.py`](../app/chat.py) | Terminal chat over `InventoryAgent` supporting 1-hop tool calling, `/sql`, `/sqlfull`, `/full`, `/rag`, and `/reset`. |

## 2. Differences between simple retrieval, tool calling, and MCP

| Dimension | Simple retrieval (RAG) | Tool calling | MCP (Model Context Protocol) |
| :--- | :--- | :--- | :--- |
| Core mechanism | Your application retrieves relevant records and inserts them into a master prompt before the model generates an answer. | You register function schemas with the model. The model outputs a structured call (`name` and `arguments`), and your code executes that function. | A standard protocol over stdio or HTTP that lets external AI clients discover and call tools exposed by a server. |
| Data selection | Application code (`retrieve_rag_context`) chooses what enters the prompt. | The model chooses the tool and arguments (`<tool_call>`). | An external MCP client chooses which exposed tool to call. |
| Database writes | Read-only. | Supports both reads and writes (for example, `adjust_item_qty("ITM-101", -5)`). | Supports whatever read or write tools the server exposes. |
| Process boundary | Runs inside your Python process. | Runs inside your Python process. | Crosses a process or network boundary between client and server. |
| CPU latency | One model pass. Latency scales with retrieved prompt length. | One hop in `fast=True` mode (about 2 to 4 seconds on Qwen2.5-3B), or two hops when adding a natural-language summary. | Transport overhead plus the client model's latency. |
| Best fit | Read-only questions over documents or compact snapshots (for example, `"Which items at STN-BLR are out of stock?"`). | Exact filtering, calculations, and actions inside your own application (for example, `"Show items at STN-BLR with qty above 10"`). | Sharing your inventory tools with Cursor, Claude Desktop, or other separate agents without copying Python code. |

## 3. Request flow comparison

```mermaid
flowchart LR
    subgraph RAG_Flow["Simple retrieval (mode=rag)"]
        R1["User question"] --> R2["retrieve_rag_context via item_service"]
        R2 --> R3["Master prompt and retrieved items"]
        R3 --> R4["Local LLM (1 pass)"]
        R4 --> R5["Grounded answer"]
    end

    subgraph Tool_Flow["Tool calling (mode=tool)"]
        T1["User question"] --> T2["Local LLM emits tool_call"]
        T2 --> T3["Execute item_service function"]
        T3 --> T4["Return table (fast=true) or 2nd LLM pass"]
    end
```

## 4. Running each layer

```bash
# 1. Inspect and seed the SQLite database
.venv/bin/python -m app.db

# 2. Run the FastAPI REST and agent server (Swagger UI at http://127.0.0.1:8000/docs)
.venv/bin/uvicorn app.api:app --reload

# 3. Chat with the local model in the terminal (tool calling, /sql, /sqlfull, /rag)
.venv/bin/python -m app.chat

# 4. Run API, semantic search, and sqlglot guard tests
.venv/bin/python -m tests.test_api
```
