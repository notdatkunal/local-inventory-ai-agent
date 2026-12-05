# Read-only architecture and guardrails for a 500-table Sybase database

This document defines the target architecture, tradeoffs, and operational guardrails for scaling this local SQLite prototype to a read-only enterprise Sybase database with more than 500 tables and millions of changing rows. It covers natural-language filtering (Use Case 1) and follow-up email, Excel, and PDF exports (Use Case 2).

## 1. Embed metadata, never live rows

With millions of changing rows, transactional data must stay live in Sybase rather than in an embedding index.

Use embeddings only for metadata and tool retrieval. Index a curated catalog of approved Sybase views, stored procedures, REST endpoints, column glossaries, and sample enum values so each user prompt narrows 500 tables down to the top 3 to 5 relevant views or tools in about 15 ms.

## 2. Two-tier read-only architecture

```mermaid
flowchart TD
    Q["User prompt"] --> Emb["Local embedding model (metadata and tool retrieval)"]
    Emb --> Cat["Curated metadata catalog (approved views, stored procedures, glossaries)"]

    Cat --> Router{"Query pattern"}

    Router -->|"Tier A: Known workflows (80%)"| Tools["Parameterized stored procedures or REST service layer"]
    Router -->|"Tier B: Ad-hoc cross-table reporting (20%)"| SQLGen["Constrained Sybase Text-to-SQL (7B to 14B coder or server LLM)"]

    SQLGen --> Guard["SQL validator (sqlglot tsql: SELECT only, view allowlist, TOP N, timeout)"]
    Guard --> Views["Sybase read replica and read-only reporting views"]
    Tools --> Views

    Views --> Handle["Session state stores result set and row cap"]
    Handle --> Export["Python renderer (table, HTML email, Excel, PDF)"]
```

### Tier A: Tool retrieval with parameterized stored procedures or REST services

Embed plain-English descriptions of your approved REST endpoints or Sybase stored procedures. On each request, retrieval passes only the top 3 to 5 matching tools to the model.

Tier A uses Sybase indexes consistently, avoids T-SQL syntax errors, enforces row and station authorization in code, and runs on a lightweight 3B CPU model.

### Tier B: Schema retrieval with constrained Text-to-SQL

Embed 20 to 50 curated read-only Sybase views instead of all 500 raw tables, enriched with business definitions, join keys, and sample values (for example, `station_code` values `STN-BLR` and `STN-DEL`).

Validate every generated query through an AST parser (`sqlglot` with the `tsql` dialect) before execution, and allow at most 1 syntax retry on a Sybase error.

While `Qwen2.5-3B` handles Tier A well, multi-table Sybase T-SQL generation in Tier B requires a larger SQL-capable model such as `Qwen2.5-Coder-7B` or `14B` on a GPU server, or an approved enterprise LLM API.

## 3. Six production risks in read-only mode

Removing write access prevents data corruption, but read-only queries against a 500-table, multi-million-row Sybase database still carry six risks:

| # | Risk | Cause on live Sybase | Mitigation |
| :--- | :--- | :--- | :--- |
| 1 | OLTP locking, full table scans, and `tempdb` exhaustion | Default Sybase read locks can block concurrent writers. Unindexed `LIKE '%...%'` filters or bad joins across million-row tables saturate CPU and `tempdb`. | Query a read replica or reporting database. Configure Sybase resource limits (`sp_add_resource_limit` for max I/O, elapsed time, and rowcount), apply client query timeouts, and use `AT ISOLATION READ UNCOMMITTED` where dirty reads are acceptable. |
| 2 | Silent wrong numbers | Legacy 500-table schemas contain lookalike tables (`inv_mstr`, `inv_hist`, `inv_staging`, `inv_archive`) and hidden active filters (`active_flag = 'Y'`, `is_deleted = 0`). Queries succeed while returning stale or double-counted totals. | Expose curated reporting views that enforce active flags and canonical joins in one place, and check regressions with an automated evaluation suite. |
| 3 | Read-side data leaks | Read-only access is not public access. Some of the 500 tables hold PII, HR records, vendor margins, or other stations' restricted data. | Grant the AI Sybase login `SELECT` only on allowlisted reporting views and stored procedures. Enforce station and user scoping in code or views, never in prompts. |
| 4 | Result-set and export blow-ups | Broad prompts such as `"all items with qty > 0, send as PDF"` can match hundreds of thousands of rows, exhaust Python memory, or exceed email attachment limits. | Inject `SELECT TOP N` and apply per-format row caps (for example, `TOP 200` for chat, email, and PDF with a truncation notice, plus a hard row cap and streaming writer for `.xlsx`). |
| 5 | Sybase T-SQL dialect errors | General open-source LLMs default to Postgres or SQLite syntax (`LIMIT`, `ILIKE`, `||`, `COALESCE`) instead of Sybase T-SQL (`TOP`, `ISNULL`, `+`, `CONVERT`, case-sensitive collations). | Use Tier A parameterized procedures for recurring workflows. In Tier B, parse and validate with `sqlglot` (`tsql`) and allow at most 1 retry. |
| 6 | Audit trail gaps and data-to-prompt injection | Enterprise deployments require a record of who ran each query. Feeding raw database text back into an LLM also creates prompt-injection risk. | Log `(user, prompt, tool_or_sql, row_count, latency_ms)` on every call. Use 1-hop Python rendering for tables, `.xlsx`, `.pdf`, and HTML emails so database cell text does not loop back into the LLM. |

## 4. Pre-production checklist

- [ ] Provision a dedicated read-only Sybase login pointing to a read replica or reporting instance with no write grants.
- [ ] Grant `SELECT` and `EXECUTE` only on allowlisted reporting views and stored procedures rather than all 500 tables.
- [ ] Enable Sybase resource limits (`sp_add_resource_limit`) and client driver query timeouts.
- [ ] Build the enriched metadata catalog for approved views and procedures (business descriptions, column definitions, indexed filter columns, sample codes).
- [ ] Set explicit row caps for chat tables, email bodies, PDF reports, and Excel `.xlsx` exports.
- [ ] Enable audit logging for user prompts, resolved tools or SQL, row counts, and generated export files.
- [ ] Expand the evaluation suite with client-approved queries and expected outputs before rollout.
