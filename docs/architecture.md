# Architecture: Reusing Business Logic Across REST, Tool Calling, MCP, and RAG

This document explains how this project avoids duplicating SQL and business logic across **FastAPI REST**, **Local LLM Tool Calling**, **Simple RAG**, and **MCP (Model Context Protocol)**, and clarifies when to use each AI pattern.

---

## 1. Shared Service Layer Architecture

Instead of writing SQL queries or stock validation inside FastAPI endpoints (which traps business logic behind HTTP), all core operations live in a single domain service layer: [`app/services/item_service.py`](../app/services/item_service.py).

Every interface layer is a thin wrapper over that same service:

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
    Service --> MCP["MCP Server (FastMCP)"]

    REST --> Clients["Web / Mobile / curl / Swagger UI"]
    ToolCall --> LLM["Local Qwen2.5-1.5B (in-process)"]
    RAG --> LLM
    MCP --> ExtAI["External MCP Clients (Cursor, Claude, other agents)"]
```

### How each layer maps to code

| Layer | File | Responsibility |
| :--- | :--- | :--- |
| **Database** | [`app/db.py`](../app/db.py) | Manages SQLite connections, `Item` schema (`ItemCode`, `ItemDesc`, `qty`, `station_code`), and initial seed data. |
| **Schemas & Errors** | [`app/schemas.py`](../app/schemas.py) | Shared Pydantic models (`Item`, `ItemCreate`, `ItemUpdate`, `QtyAdjustRequest`, `StationSummary`, `AgentAskRequest`, `AgentAskResponse`) and domain exceptions (`ItemNotFoundError`, `ItemAlreadyExistsError`, `InsufficientStockError`). |
| **Service Layer** | [`app/services/item_service.py`](../app/services/item_service.py) | All SQL queries, filtering, stock-floor validation (`qty >= 0`), and station summaries. |
| **REST API** | [`app/api.py`](../app/api.py) | Thin FastAPI routes translating HTTP requests/status codes to `item_service` calls (plus `POST /agent/ask`). Clear `operation_id`s also allow optional auto-mounting with `FastMCP.from_fastapi(app)`. |
| **AI Agent & RAG** | [`app/agent.py`](../app/agent.py) | Wraps `item_service` functions as LLM tools (`mode="tool"`) and feeds `item_service` rows into a master prompt (`mode="rag"`), powered by [`tool_service.py`](../tool_service.py). |
| **Interactive CLI** | [`app/chat.py`](../app/chat.py) | Terminal chat interface over `InventoryAgent` supporting tool calling, `/fast` 1-hop routing, and `/rag`. |

---

## 2. Difference Between Simple RAG, Tool Calling, and MCP

| Dimension | Simple RAG | Tool Calling | MCP (Model Context Protocol) |
| :--- | :--- | :--- | :--- |
| **Core idea** | **Fetch first, then ask LLM.** Your code retrieves relevant records and injects them into a master prompt before generation. | **LLM decides what to run.** The LLM selects a function + JSON arguments from registered schemas; your app executes it and returns the result. | **Standardized protocol for sharing tools.** Exposes tools/resources over stdio or HTTP so *any* external AI host/client can discover and call them. |
| **Who chooses the data?** | Your application retriever (`retrieve_rag_context`) | The LLM itself (`<tool_call>`) | An external MCP client/agent |
| **Can it mutate the DB?** | **No** (read-only Q&A, lookups, summaries) | **Yes** (e.g., `adjust_item_qty("ITM-101", -5)`, `create_item(...)`) | **Yes** (any read/write tools exposed by the MCP server) |
| **Execution boundary** | In-process (inside your Python app) | In-process (inside your Python app) | Cross-process / cross-app protocol boundary |
| **Latency profile (CPU)** | 1 LLM pass (prompt size depends on retrieved context) | 1 hop in `fast=True` mode (~1–2s), 2 hops for natural-language summary (~4–5s) | Transport overhead + client LLM latency |
| **Best used for** | Grounded read-only Q&A (*"Which items at STN-BLR are out of stock?"*) | Actions & structured queries inside your own app (*"Deduct 5 from ITM-101"*) | Plugging your inventory tools into Cursor, Claude Desktop, or other independent agents |

### Quick Mental Model

* **Simple RAG** = Give the AI a fresh cheat sheet before asking the question.
* **Tool Calling** = Give the AI buttons it can press inside your own application.
* **MCP** = Put those buttons behind a universal plug so *any* AI client can discover and press them.

---

## 3. Request Flow Comparison

```mermaid
flowchart LR
    subgraph RAG_Flow["Simple RAG (mode=rag)"]
        R1["User Question"] --> R2["retrieve_rag_context() via item_service"]
        R2 --> R3["Master Prompt + Retrieved Items"]
        R3 --> R4["Local LLM (1 pass)"]
        R4 --> R5["Grounded Answer"]
    end

    subgraph Tool_Flow["Tool Calling (mode=tool)"]
        T1["User Question"] --> T2["Local LLM emits tool_call"]
        T2 --> T3["Execute item_service function"]
        T3 --> T4["Return JSON (fast=true) or 2nd LLM pass"]
    end
```

---

## 4. Running Each Layer

```bash
# 1. Inspect / seed SQLite DB
.venv/bin/python -m app.db

# 2. Run FastAPI REST + AI Agent server (Swagger UI: http://127.0.0.1:8000/docs)
.venv/bin/uvicorn app.api:app --reload

# 3. Chat with the local AI model in the terminal (Tool Calling + /fast + /rag)
.venv/bin/python -m app.chat

# 4. Run API & service-layer tests
.venv/bin/python -m tests.test_api
```
