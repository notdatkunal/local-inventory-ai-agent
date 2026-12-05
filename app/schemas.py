from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ItemBase(BaseModel):
    ItemDesc: str = Field(..., min_length=1, description="Human-readable item description")
    qty: int = Field(..., ge=0, description="Available stock quantity")
    station_code: str = Field(..., min_length=1, description="Station identifier (e.g. STN-BLR)")


class ItemCreate(ItemBase):
    ItemCode: str = Field(..., min_length=1, description="Unique item code (e.g. ITM-101)")


class ItemUpdate(BaseModel):
    ItemDesc: str | None = Field(default=None, min_length=1)
    qty: int | None = Field(default=None, ge=0)
    station_code: str | None = Field(default=None, min_length=1)


class QtyAdjustRequest(BaseModel):
    delta: int = Field(..., description="Quantity change: positive to add stock, negative to deduct")


class Item(ItemBase):
    ItemCode: str


class StationSummary(BaseModel):
    station_code: str
    item_count: int
    total_qty: int
    out_of_stock_count: int


class SemanticItemMatch(BaseModel):
    item: Item
    score: float


class SqlQueryResult(BaseModel):
    sql: str
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    truncated: bool = False


class AgentAskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Natural-language question or command for the inventory AI")
    mode: Literal["tool", "rag", "sql"] = Field(
        default="tool",
        description=(
            "'tool' uses typed function calling; "
            "'rag' uses Simple RAG + master prompt; "
            "'sql' uses Dynamic Schema-RAG (BGE embeddings) + guarded read-only Text-to-SQL (sqlglot)"
        ),
    )
    fast: bool = Field(
        default=False,
        description="In 'tool' or 'sql' mode, render exact deterministic tables in 1 hop without a 2nd LLM summary pass",
    )


class AgentToolTrace(BaseModel):
    name: str
    arguments: dict[str, Any]
    result: Any = None


class AgentAskResponse(BaseModel):
    mode: Literal["tool", "rag", "sql"]
    answer: str
    tool_calls: list[AgentToolTrace] = Field(default_factory=list)
    retrieved_items: list[Item] = Field(default_factory=list)
    retrieved_schemas: list[str] = Field(default_factory=list)
    generated_sql: str | None = None
    rows: list[dict[str, Any]] = Field(default_factory=list)
    latency_ms: float
    tokens_per_sec: float


class ItemNotFoundError(Exception):
    pass


class ItemAlreadyExistsError(Exception):
    pass


class InsufficientStockError(Exception):
    pass


class SqlGuardError(Exception):
    """Raised when a generated SQL statement violates read-only AST or allowlist rules."""
    pass
