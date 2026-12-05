"""
Dynamic Schema-RAG + Guarded Read-Only Text-to-SQL service.

Implements the production pattern documented in `docs/sybase-readonly-architecture.md`:
1. Embed curated table/view DDLs + business glossaries (never live transactional rows).
2. Retrieve only the top-k relevant schema cards per user question via local embeddings.
3. Validate & rewrite LLM-generated SQL with `sqlglot` AST checks:
   - Single SELECT / UNION statement only (blocks DROP, UPDATE, DELETE, INSERT, PRAGMA, ATTACH, etc.)
   - Strict table/view allowlist (blocks InternalAuditLog, sqlite_master, etc.)
   - Automatic LIMIT injection/clamping (prevents OOM on large result sets)
4. Execute strictly over a read-only SQLite URI connection (`?mode=ro` + `PRAGMA query_only = ON`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sqlglot
from sqlglot import exp

from app.db import get_readonly_connection
from app.schemas import SqlGuardError, SqlQueryResult
from app.services.embedding_service import get_embedder

DEFAULT_MAX_LIMIT = 100
_FORBIDDEN_FUNCTIONS = frozenset({"load_extension", "sqlite_version"})
_CODE_FENCE_RE = re.compile(r"^```(?:sql)?\s*|\s*```$", re.IGNORECASE | re.DOTALL)
_TSQL_TOP_RE = re.compile(r"^\s*SELECT\s+(?:DISTINCT\s+)?TOP\s+\d+\b", re.IGNORECASE)


@dataclass(frozen=True)
class SchemaCard:
    name: str
    object_type: str  # "view" | "table"
    description: str
    ddl: str
    sample_values: str

    def embedding_text(self) -> str:
        return (
            f"{self.object_type.upper()} {self.name}: {self.description}\n"
            f"Sample values: {self.sample_values}\n"
            f"{self.ddl}"
        )

    def prompt_block(self) -> str:
        return (
            f"-- {self.object_type.upper()}: {self.name}\n"
            f"-- Purpose: {self.description}\n"
            f"-- Examples: {self.sample_values}\n"
            f"{self.ddl.strip()}"
        )


SCHEMA_CATALOG: tuple[SchemaCard, ...] = (
    SchemaCard(
        name="v_inventory_overview",
        object_type="view",
        description=(
            "Curated read-only reporting view combining Item stock, Station region & manager, "
            "Supplier name & lead time, unit cost, reorder level, and computed stock_value (qty * unit_cost). "
            "Preferred default view for cross-table inventory, reorder, regional, manager, cost, and supplier reports."
        ),
        ddl=(
            "CREATE VIEW v_inventory_overview (\n"
            "    ItemCode TEXT, ItemDesc TEXT, qty INTEGER, station_code TEXT,\n"
            "    station_name TEXT, region TEXT, manager_name TEXT, manager_email TEXT,\n"
            "    supplier_code TEXT, supplier_name TEXT, lead_time_days INTEGER,\n"
            "    unit_cost REAL, reorder_level INTEGER, stock_value REAL\n"
            ");"
        ),
        sample_values=(
            "station_code: STN-BLR, STN-DEL, STN-MUM, STN-HYD | "
            "region: South, North, West | "
            "supplier_code: SUP-01..SUP-04 | reorder check: qty < reorder_level"
        ),
    ),
    SchemaCard(
        name="Item",
        object_type="table",
        description=(
            "Core inventory items table with ItemCode, ItemDesc (product/part description), "
            "qty (current stock quantity >= 0), and station_code."
        ),
        ddl=(
            "CREATE TABLE Item (\n"
            "    ItemCode TEXT PRIMARY KEY,\n"
            "    ItemDesc TEXT NOT NULL,\n"
            "    qty INTEGER NOT NULL,\n"
            "    station_code TEXT NOT NULL\n"
            ");"
        ),
        sample_values="ItemCode: ITM-101..ITM-403 | station_code: STN-BLR, STN-DEL, STN-MUM, STN-HYD",
    ),
    SchemaCard(
        name="Station",
        object_type="table",
        description=(
            "Warehouse stations master table with station_code, station_name, geographic region "
            "(South, North, West), station manager_name, and manager_email."
        ),
        ddl=(
            "CREATE TABLE Station (\n"
            "    station_code TEXT PRIMARY KEY,\n"
            "    station_name TEXT NOT NULL,\n"
            "    region TEXT NOT NULL,\n"
            "    manager_name TEXT NOT NULL,\n"
            "    manager_email TEXT NOT NULL\n"
            ");"
        ),
        sample_values="STN-BLR (Bengaluru Main Hub, South), STN-DEL (North), STN-MUM (West), STN-HYD (South)",
    ),
    SchemaCard(
        name="Supplier",
        object_type="table",
        description=(
            "Vendors and suppliers table with supplier_code, supplier_name, delivery lead_time_days, "
            "and vendor contact_email."
        ),
        ddl=(
            "CREATE TABLE Supplier (\n"
            "    supplier_code TEXT PRIMARY KEY,\n"
            "    supplier_name TEXT NOT NULL,\n"
            "    lead_time_days INTEGER NOT NULL,\n"
            "    contact_email TEXT NOT NULL\n"
            ");"
        ),
        sample_values="SUP-01 Apex Fluid & Hydraulics (5d), SUP-02 VoltEdge (7d), SUP-03 Indus Fasteners (3d), SUP-04 SafeGuard (10d)",
    ),
    SchemaCard(
        name="ItemSupplier",
        object_type="table",
        description=(
            "Mapping between ItemCode and supplier_code including per-unit purchase cost (unit_cost) "
            "and minimum reorder_level threshold."
        ),
        ddl=(
            "CREATE TABLE ItemSupplier (\n"
            "    ItemCode TEXT PRIMARY KEY,\n"
            "    supplier_code TEXT NOT NULL,\n"
            "    unit_cost REAL NOT NULL,\n"
            "    reorder_level INTEGER NOT NULL\n"
            ");"
        ),
        sample_values="unit_cost in USD (9.5 - 460.0) | reorder_level (5 - 100)",
    ),
)

ALLOWED_OBJECTS: frozenset[str] = frozenset(card.name.lower() for card in SCHEMA_CATALOG)


def retrieve_schema_cards(
    question: str,
    top_k: int = 3,
    catalog: tuple[SchemaCard, ...] = SCHEMA_CATALOG,
) -> list[tuple[SchemaCard, float]]:
    """
    Metadata Schema-RAG: embeds curated table/view DDLs and returns the top-k
    most relevant SchemaCards for a user question (~12 ms on CPU).
    """
    embedder = get_embedder()
    q_vec = embedder.embed_query(question)
    scored: list[tuple[SchemaCard, float]] = []
    for card in catalog:
        d_vec = embedder.embed_document(card.embedding_text())
        score = float(np.dot(q_vec, d_vec))
        scored.append((card, round(score, 4)))
    scored.sort(key=lambda pair: (-pair[1], pair[0].name))
    top = scored[:top_k]

    # When the curated reporting view is retrieved alongside Item/ItemSupplier,
    # return the view alone so a small SQL model doesn't query `Item` for joined
    # columns (like `region`/`reorder_level`) or self-join `Item` with the view.
    overview_match = next((pair for pair in top if pair[0].name == "v_inventory_overview"), None)
    if overview_match is not None:
        return [overview_match]
    return top[:2]


def find_restricted_table_mention(
    question: str,
    db_path: str | Path | None = None,
    allowed_objects: frozenset[str] = ALLOWED_OBJECTS,
) -> str | None:
    """
    Detect if a user explicitly named an existing restricted table/system catalog
    (e.g. InternalAuditLog, sqlite_master) so the harness rejects it immediately
    instead of letting the LLM substitute an allowed view.
    """
    q_lower = question.lower()
    for sys_tbl in ("sqlite_master", "sqlite_schema", "sqlite_temp_master"):
        if re.search(rf"\b{re.escape(sys_tbl)}\b", q_lower):
            return sys_tbl

    with get_readonly_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
        ).fetchall()
    for row in rows:
        name = str(row["name"])
        if name.lower() not in allowed_objects and not name.startswith("sqlite_"):
            if re.search(rf"\b{re.escape(name.lower())}\b", q_lower):
                return name
    return None


def _strip_sql_wrappers(raw_sql: str) -> str:
    cleaned = raw_sql.strip()
    cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    return cleaned


def validate_and_rewrite_readonly_sql(
    raw_sql: str,
    allowed_objects: frozenset[str] = ALLOWED_OBJECTS,
    max_limit: int = DEFAULT_MAX_LIMIT,
) -> str:
    """
    Parse SQL via sqlglot AST and enforce strict read-only safety:
    - Exactly one SELECT / UNION query (blocks DDL/DML/PRAGMA/ATTACH)
    - Every referenced table/view must be in `allowed_objects` (respecting CTE aliases)
    - Translates T-SQL `TOP N` into SQLite `LIMIT N` cleanly if emitted
    - Injects or clamps `LIMIT <= max_limit`
    """
    cleaned = _strip_sql_wrappers(raw_sql)
    if not cleaned:
        raise SqlGuardError("Empty SQL query.")

    # Parse with tsql first if query uses Sybase/T-SQL `SELECT TOP N`, otherwise sqlite
    primary_dialect = "tsql" if _TSQL_TOP_RE.match(cleaned) else "sqlite"
    fallback_dialect = "sqlite" if primary_dialect == "tsql" else "tsql"
    parsed: list[exp.Expression | None]
    try:
        parsed = sqlglot.parse(cleaned, read=primary_dialect)
    except sqlglot.errors.ParseError:
        try:
            parsed = sqlglot.parse(cleaned, read=fallback_dialect)
        except sqlglot.errors.ParseError as exc:
            raise SqlGuardError(f"SQL syntax error: {exc}") from exc

    statements = [stmt for stmt in parsed if stmt is not None]
    if len(statements) != 1:
        raise SqlGuardError("Only a single SELECT statement is allowed (stacked queries blocked).")

    stmt = statements[0]
    if not isinstance(stmt, (exp.Select, exp.Union)):
        raise SqlGuardError(
            f"Only read-only SELECT queries are allowed (got {stmt.key.upper()})."
        )

    # Collect CTE alias names so `WITH my_cte AS (...) SELECT * FROM my_cte` is allowed
    cte_names: set[str] = {
        cte.alias_or_name.lower()
        for cte in stmt.find_all(exp.CTE)
        if cte.alias_or_name
    }

    # Check every table reference across main query, joins, subqueries, and CTE bodies
    referenced_tables = [tbl.name for tbl in stmt.find_all(exp.Table) if tbl.name]
    if not referenced_tables:
        raise SqlGuardError("Query must reference at least one allowlisted table or view.")

    for table_name in referenced_tables:
        t_lower = table_name.lower()
        if t_lower in cte_names:
            continue
        if t_lower not in allowed_objects:
            raise SqlGuardError(
                f"Access denied to table/view '{table_name}'. "
                f"Allowed objects: {', '.join(sorted(allowed_objects))}."
            )

    # Block dangerous SQLite functions
    for func in stmt.find_all(exp.Anonymous):
        if func.name.lower() in _FORBIDDEN_FUNCTIONS:
            raise SqlGuardError(f"Function '{func.name}' is not allowed.")

    # Enforce LIMIT <= max_limit on top-level query
    existing_limit = stmt.args.get("limit")
    if existing_limit is None:
        stmt = stmt.limit(max_limit)
    else:
        limit_expr = existing_limit.expression
        if isinstance(limit_expr, exp.Literal) and limit_expr.is_int:
            if int(limit_expr.this) > max_limit:
                stmt = stmt.limit(max_limit)
        else:
            stmt = stmt.limit(max_limit)

    return stmt.sql(dialect="sqlite")


def execute_readonly_sql(
    raw_sql: str,
    db_path: str | Path | None = None,
    allowed_objects: frozenset[str] = ALLOWED_OBJECTS,
    max_limit: int = DEFAULT_MAX_LIMIT,
) -> SqlQueryResult:
    """Validate SQL through AST guardrails and run it on a strictly read-only SQLite connection."""
    safe_sql = validate_and_rewrite_readonly_sql(
        raw_sql,
        allowed_objects=allowed_objects,
        max_limit=max_limit,
    )
    with get_readonly_connection(db_path) as conn:
        cursor = conn.execute(safe_sql)
        columns = [desc[0] for desc in (cursor.description or [])]
        fetched = cursor.fetchmany(max_limit + 1)

    truncated = len(fetched) > max_limit
    rows = [dict(r) for r in fetched[:max_limit]]
    return SqlQueryResult(
        sql=safe_sql,
        columns=columns,
        rows=rows,
        row_count=len(rows),
        truncated=truncated,
    )
