# Production Architecture & Read-Only Guardrails: 500-Table Live Sybase DB

This document captures the target architecture, tradeoffs, and operational guardrails for scaling this local SQLite prototype to a **read-only enterprise Sybase database (500+ tables, millions of live rows)** supporting natural-language querying (Use Case 1) and follow-up Email / Excel / PDF exports (Use Case 2).

---

## 1. Core Design Principle: Embed Metadata, Never Live Rows

With millions of continuously changing rows, **transactional data must stay live in Sybase**—never embedded into a vector database.

Instead, embeddings are used strictly for **Metadata / Tool RAG**: indexing a curated catalog of approved **Sybase Views, Stored Procedures, REST endpoints, column glossaries, and sample enum values** so each user prompt narrows 500+ tables down to the top 3–5 relevant views or tools in ~15 ms.

---

## 2. Two-Tier Read-Only Architecture

```mermaid
flowchart TD
    Q["User Prompt"] --> Emb["Local Embedding Model (Metadata / Tool Retrieval)"]
    Emb --> Cat["Curated Metadata Catalog (Approved Views, Stored Procs, Glossaries)"]

    Cat --> Router{"Query Pattern"}

    Router -->|"Tier A: Known Workflows (80%)"| Tools["Parameterized Stored Procs / REST Service Layer"]
    Router -->|"Tier B: Ad-Hoc Cross-Table Reporting (20%)"| SQLGen["Constrained Sybase Text-to-SQL (7B-14B Coder / Server LLM)"]

    SQLGen --> Guard["SQL Harness Guard (sqlglot tsql: SELECT-only, View Allowlist, TOP N, Timeout)"]
    Guard --> Views["Sybase Read Replica / Read-Only Reporting Views"]
    Tools --> Views

    Views --> Handle["Session Harness stores Result Set + Row Cap"]
    Handle --> Export["Deterministic Renderer (Table / HTML Email / Excel / PDF)"]
```

### Tier A — Tool-RAG + Parameterized Stored Procedures / REST Services *(Recommended Primary Path)*
* Embed plain-English descriptions of your **approved REST endpoints / Sybase stored procedures** (even across dozens of workflows).
* On each request, retrieval surfaces only the **top 3–5 matching tools** to the LLM.
* **Strengths:** Uses Sybase indexes predictably, zero T-SQL syntax errors, airtight row/station AuthZ, and works reliably even on a lightweight **3B CPU model**.

### Tier B — Schema-RAG + Constrained Text-to-SQL *(For Open-Ended Reporting)*
* Embed **20–50 curated read-only Sybase Views** (not raw 500 tables), enriched with business definitions, join keys, and sample values (e.g., `station_code: STN-BLR, STN-DEL`).
* Validate every generated query through an AST parser (`sqlglot` with `tsql` dialect) before execution, with at most **1 self-heal retry** on Sybase error.
* **Model Sizing Note:** While `Qwen2.5-3B` works well for **Tier A**, multi-table Sybase T-SQL generation (**Tier B**) requires a stronger SQL model (e.g., `Qwen2.5-Coder-7B / 14B` on a GPU server or an approved enterprise LLM endpoint).

---

## 3. The 6 Production Risks (Even in Read-Only Mode)

Removing write access prevents data corruption, **but read-only access on a 500-table, multi-million-row Sybase DB still carries six critical risks**:

| # | Risk | Why It Happens on Live Sybase | Required Mitigation |
| :--- | :--- | :--- | :--- |
| **1** | **OLTP Locking, Table Scans & `tempdb` Exhaustion** | Default Sybase read locks can block concurrent OLTP writers; unindexed `LIKE '%...%'` or bad joins across million-row tables saturate CPU/`tempdb`. | Query a **read replica / reporting DB**; configure Sybase resource limits (`sp_add_resource_limit` for max I/O, elapsed time, and rowcount); apply strict query timeouts and `AT ISOLATION READ UNCOMMITTED` where dirty reads are acceptable. |
| **2** | **Silent Wrong Numbers** | 500-table legacy DBs contain lookalike tables (`inv_mstr`, `inv_hist`, `inv_staging`, `inv_archive`) and hidden filters (`active_flag = 'Y'`, `is_deleted = 0`). Queries succeed with zero errors while returning stale or double-counted totals. | Never expose all 500 raw tables. Expose **curated reporting Views** that bake in active flags and canonical joins once, and guard regressions with an automated **eval harness**. |
| **3** | **Read-Side Data Leaks (AuthZ)** | Read-only does not mean public—500 tables likely include PII, HR/payroll, vendor margins, or restricted stations/tenants. | Grant the AI Sybase login `SELECT` **only** on the explicit allowlist of approved Views / Stored Procs. Enforce station/user scoping deterministically in code or Views—never in prompts. |
| **4** | **Result-Set & Export Blow-Ups** | A broad prompt (*"all items with qty > 0, send as PDF"*) on millions of rows can OOM the service or generate oversized email attachments. | Enforce mandatory **`SELECT TOP N`** and per-format caps (e.g., **TOP 200** for chat/email/PDF with a truncation notice; hard cap + streaming writer for `.xlsx`). |
| **5** | **Sybase T-SQL Dialect Mismatches** | General open-source LLMs default to Postgres/SQLite syntax (`LIMIT`, `ILIKE`, `||`, `COALESCE`) rather than Sybase T-SQL (`TOP`, `ISNULL`, `+`, `CONVERT`, case-sensitive collations). | Prefer **Tier A** parameterized procedures/tools for recurring flows; in **Tier B**, enforce `sqlglot` (`tsql`) parsing/rewriting + 1 bounded retry. |
| **6** | **Auditability & Data-to-Prompt Injection** | Enterprise clients require audit trails of who queried what, and feeding raw DB text fields back into an LLM creates prompt-injection risk. | Log `(user, prompt, tool_or_sql, row_count, latency_ms)` on every call, and use **1-hop deterministic rendering** (Python formats tables, `.xlsx`, `.pdf`, and HTML emails directly so DB cell text never loops back into the LLM). |

---

## 4. Pre-Production Checklist (Client / DBA Alignment)

- [ ] **Dedicated read-only Sybase login** pointing to a read replica / reporting instance (no write grants anywhere).
- [ ] **Explicit object allowlist:** `SELECT` / `EXECUTE` granted only on approved reporting Views and Stored Procedures (never `db_datareader` across all 500 tables).
- [ ] **Sybase resource limits & timeouts** enabled (`sp_add_resource_limit` + client driver query timeout).
- [ ] **Enriched metadata catalog** prepared for the approved Views/Procs (business descriptions, column meanings, indexed filter columns, sample codes).
- [ ] **Row caps defined per channel:** Chat table, Email body, PDF report, and Excel `.xlsx` attachment.
- [ ] **Audit logging enabled** for all natural-language requests, resolved tool/SQL calls, row counts, and export artifacts.
- [ ] **Eval harness expanded** with client-approved golden queries and expected outputs before rollout.
