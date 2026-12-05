from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Query, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.agent import get_inventory_agent
from app.db import init_db
from app.schemas import (
    AgentAskRequest,
    AgentAskResponse,
    InsufficientStockError,
    Item,
    ItemAlreadyExistsError,
    ItemCreate,
    ItemNotFoundError,
    ItemUpdate,
    QtyAdjustRequest,
    SemanticItemMatch,
    SqlGuardError,
    SqlQueryResult,
    StationSummary,
)
from app.services import embedding_service, item_service, sql_rag_service


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db(seed=True)
    yield


app = FastAPI(
    title="Inventory Item API",
    version="0.1.0",
    description="REST API over the shared item_service layer (reusable by MCP, tool calling, and RAG).",
    lifespan=lifespan,
)


@app.exception_handler(ItemNotFoundError)
async def _not_found_handler(_request: Request, exc: ItemNotFoundError) -> JSONResponse:
    return JSONResponse(status_code=status.HTTP_404_NOT_FOUND, content={"detail": str(exc)})


@app.exception_handler(ItemAlreadyExistsError)
async def _conflict_handler(_request: Request, exc: ItemAlreadyExistsError) -> JSONResponse:
    return JSONResponse(status_code=status.HTTP_409_CONFLICT, content={"detail": str(exc)})


@app.exception_handler(InsufficientStockError)
async def _stock_error_handler(_request: Request, exc: InsufficientStockError) -> JSONResponse:
    return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content={"detail": str(exc)})


@app.exception_handler(SqlGuardError)
async def _sql_guard_handler(_request: Request, exc: SqlGuardError) -> JSONResponse:
    return JSONResponse(status_code=status.HTTP_403_FORBIDDEN, content={"detail": str(exc)})


class ReadonlySqlRequest(BaseModel):
    sql: str = Field(..., min_length=1, description="Read-only SELECT query over allowlisted tables/views")
    max_limit: int = Field(default=100, ge=1, le=500)


@app.get("/health", operation_id="health_check")
def health() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}


@app.get("/items", response_model=list[Item], operation_id="list_items")
def list_items(
    station_code: str | None = Query(default=None, description="Filter by station code, e.g. STN-BLR"),
    query: str | None = Query(default=None, description="Search substring in ItemCode or ItemDesc"),
    min_qty: int | None = Query(default=None, ge=0, description="Return items with qty >= min_qty (or > when min_qty_exclusive=true)"),
    min_qty_exclusive: bool = Query(default=False, description="When true, use strict qty > min_qty ('above') instead of qty >= min_qty"),
    max_qty: int | None = Query(default=None, ge=0, description="Return items with qty <= max_qty (or < when max_qty_exclusive=true)"),
    max_qty_exclusive: bool = Query(default=False, description="When true, use strict qty < max_qty ('less than' / 'below') instead of qty <= max_qty"),
) -> list[Item]:
    """List inventory items with optional station, search keyword, min_qty, and max_qty filters."""
    return item_service.list_items(
        station_code=station_code,
        query=query,
        min_qty=min_qty,
        min_qty_exclusive=min_qty_exclusive,
        max_qty=max_qty,
        max_qty_exclusive=max_qty_exclusive,
    )


@app.get("/items/semantic-search", response_model=list[SemanticItemMatch], operation_id="semantic_search_items")
def semantic_search_items(
    query: str = Query(..., min_length=1, description="Natural-language / synonym query, e.g. 'fasteners for mounting'"),
    station_code: str | None = Query(default=None, description="Optional hard SQL filter on station_code"),
    min_qty: int | None = Query(default=None, ge=0, description="Optional hard SQL filter on min_qty"),
    min_qty_exclusive: bool = Query(default=False, description="Strict > when true"),
    top_k: int = Query(default=5, ge=1, le=20),
    min_score: float = Query(default=0.50, ge=0.0, le=1.0),
) -> list[SemanticItemMatch]:
    """Hybrid search: exact SQL filters + local BGE embedding semantic ranking over ItemDesc."""
    return embedding_service.semantic_search_items(
        query=query,
        station_code=station_code,
        min_qty=min_qty,
        min_qty_exclusive=min_qty_exclusive,
        top_k=top_k,
        min_score=min_score,
    )


@app.get("/items/{item_code}", response_model=Item, operation_id="get_item")
def get_item(item_code: str) -> Item:
    """Get a single inventory item by ItemCode."""
    return item_service.get_item(item_code)


@app.post("/items", response_model=Item, status_code=status.HTTP_201_CREATED, operation_id="create_item")
def create_item(payload: ItemCreate) -> Item:
    """Create a new inventory item."""
    return item_service.create_item(payload)


@app.put("/items/{item_code}", response_model=Item, operation_id="update_item")
def update_item(item_code: str, payload: ItemUpdate) -> Item:
    """Update description, quantity, or station_code for an existing item."""
    return item_service.update_item(item_code, payload)


@app.patch("/items/{item_code}/qty", response_model=Item, operation_id="adjust_item_qty")
def adjust_item_qty(item_code: str, payload: QtyAdjustRequest) -> Item:
    """Add or deduct stock quantity for an item."""
    return item_service.adjust_item_qty(item_code, payload.delta)


@app.delete("/items/{item_code}", operation_id="delete_item")
def delete_item(item_code: str) -> dict[str, str]:
    """Delete an inventory item by ItemCode."""
    return item_service.delete_item(item_code)


@app.get("/stations/summary", response_model=list[StationSummary], operation_id="get_station_summary")
def get_station_summary(
    station_code: str | None = Query(default=None, description="Optional station code filter"),
) -> list[StationSummary]:
    """Get item counts, total stock quantity, and out-of-stock counts per station."""
    return item_service.get_station_summary(station_code=station_code)


@app.post("/sql/query", response_model=SqlQueryResult, operation_id="run_readonly_sql")
def run_readonly_sql(payload: ReadonlySqlRequest) -> SqlQueryResult:
    """Validate SQL through sqlglot AST guardrails and execute strictly read-only."""
    return sql_rag_service.execute_readonly_sql(
        raw_sql=payload.sql,
        max_limit=payload.max_limit,
    )


@app.post("/agent/ask", response_model=AgentAskResponse, operation_id="ask_inventory_agent")
def ask_inventory_agent(payload: AgentAskRequest) -> AgentAskResponse:
    """Ask the local AI model using typed tools ('tool'), Simple RAG ('rag'), or Dynamic Schema-RAG SQL ('sql')."""
    return get_inventory_agent().ask(
        question=payload.question,
        mode=payload.mode,
        fast=payload.fast,
    )
