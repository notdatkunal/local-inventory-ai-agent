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


class AgentAskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Natural-language question or command for the inventory AI")
    mode: Literal["tool", "rag"] = Field(
        default="tool",
        description="'tool' uses function calling (can read & mutate DB); 'rag' uses Simple RAG + master prompt (read-only)",
    )
    fast: bool = Field(
        default=False,
        description="In 'tool' mode, return structured tool results in 1 LLM hop (~1s) without a 2nd summary pass",
    )


class AgentToolTrace(BaseModel):
    name: str
    arguments: dict[str, Any]
    result: Any = None


class AgentAskResponse(BaseModel):
    mode: Literal["tool", "rag"]
    answer: str
    tool_calls: list[AgentToolTrace] = Field(default_factory=list)
    retrieved_items: list[Item] = Field(default_factory=list)
    latency_ms: float
    tokens_per_sec: float


class ItemNotFoundError(Exception):
    pass


class ItemAlreadyExistsError(Exception):
    pass


class InsufficientStockError(Exception):
    pass
