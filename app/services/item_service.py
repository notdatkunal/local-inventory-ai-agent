"""
Shared domain service layer for the Item inventory table.

FastAPI routes, MCP tools, local tool-calling agents, and RAG loaders all call
these functions directly—keeping SQL, validation, and stock rules in one place.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from app.db import get_connection
from app.schemas import (
    InsufficientStockError,
    Item,
    ItemAlreadyExistsError,
    ItemCreate,
    ItemNotFoundError,
    ItemUpdate,
    StationSummary,
)


def _row_to_item(row: sqlite3.Row) -> Item:
    return Item(
        ItemCode=row["ItemCode"],
        ItemDesc=row["ItemDesc"],
        qty=row["qty"],
        station_code=row["station_code"],
    )


_QUERY_FILLER = {"the", "a", "an", "for", "of", "item", "items", "product", "products"}


def _normalize_search_token(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith(("ches", "shes", "xes", "ses")):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _tokenize_query(query: str) -> list[str]:
    raw_tokens = re.findall(r"[a-z0-9-]+", query.lower())
    meaningful = [t for t in raw_tokens if t not in _QUERY_FILLER]
    tokens = meaningful or raw_tokens
    return [_normalize_search_token(t) for t in tokens]


def list_items(
    station_code: str | None = None,
    query: str | None = None,
    min_qty: int | None = None,
    min_qty_exclusive: bool = False,
    max_qty: int | None = None,
    max_qty_exclusive: bool = False,
    db_path: str | Path | None = None,
) -> list[Item]:
    """List items with optional filtering by station_code, multi-token text query, min_qty (> or >=), or max_qty (< or <=)."""
    clauses: list[str] = []
    params: list[object] = []

    if station_code:
        clauses.append("UPPER(station_code) = UPPER(?)")
        params.append(station_code.strip())
    if query:
        tokens = _tokenize_query(query)
        for tok in tokens:
            clauses.append("LOWER(ItemCode || ' ' || ItemDesc) LIKE ?")
            params.append(f"%{tok}%")
    if min_qty is not None:
        op = ">" if min_qty_exclusive else ">="
        clauses.append(f"qty {op} ?")
        params.append(min_qty)
    if max_qty is not None:
        op = "<" if max_qty_exclusive else "<="
        clauses.append(f"qty {op} ?")
        params.append(max_qty)

    sql = "SELECT ItemCode, ItemDesc, qty, station_code FROM Item"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY ItemCode"

    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_row_to_item(r) for r in rows]


def get_item(item_code: str, db_path: str | Path | None = None) -> Item:
    """Fetch a single item by its ItemCode."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT ItemCode, ItemDesc, qty, station_code FROM Item WHERE UPPER(ItemCode) = UPPER(?)",
            (item_code.strip(),),
        ).fetchone()
    if row is None:
        raise ItemNotFoundError(f"Item '{item_code}' not found")
    return _row_to_item(row)


def create_item(payload: ItemCreate, db_path: str | Path | None = None) -> Item:
    """Insert a new item into the Item table."""
    with get_connection(db_path) as conn:
        try:
            conn.execute(
                """
                INSERT INTO Item (ItemCode, ItemDesc, qty, station_code)
                VALUES (?, ?, ?, ?)
                """,
                (payload.ItemCode.strip(), payload.ItemDesc.strip(), payload.qty, payload.station_code.strip()),
            )
        except sqlite3.IntegrityError as exc:
            raise ItemAlreadyExistsError(f"Item '{payload.ItemCode}' already exists") from exc
    return get_item(payload.ItemCode, db_path=db_path)


def update_item(
    item_code: str, payload: ItemUpdate, db_path: str | Path | None = None
) -> Item:
    """Update fields on an existing item."""
    existing = get_item(item_code, db_path=db_path)
    new_desc = payload.ItemDesc.strip() if payload.ItemDesc is not None else existing.ItemDesc
    new_qty = payload.qty if payload.qty is not None else existing.qty
    new_station = (
        payload.station_code.strip() if payload.station_code is not None else existing.station_code
    )

    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE Item
            SET ItemDesc = ?, qty = ?, station_code = ?
            WHERE ItemCode = ?
            """,
            (new_desc, new_qty, new_station, existing.ItemCode),
        )
    return get_item(existing.ItemCode, db_path=db_path)


def adjust_item_qty(
    item_code: str, delta: int, db_path: str | Path | None = None
) -> Item:
    """Adjust stock quantity by delta (positive to add, negative to deduct) without going below zero."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT ItemCode, ItemDesc, qty, station_code FROM Item WHERE UPPER(ItemCode) = UPPER(?)",
            (item_code.strip(),),
        ).fetchone()
        if row is None:
            raise ItemNotFoundError(f"Item '{item_code}' not found")
        new_qty = row["qty"] + delta
        if new_qty < 0:
            raise InsufficientStockError(
                f"Cannot deduct {abs(delta)} from '{row['ItemCode']}': only {row['qty']} in stock"
            )
        conn.execute(
            "UPDATE Item SET qty = ? WHERE ItemCode = ?",
            (new_qty, row["ItemCode"]),
        )
        updated = conn.execute(
            "SELECT ItemCode, ItemDesc, qty, station_code FROM Item WHERE ItemCode = ?",
            (row["ItemCode"],),
        ).fetchone()
    return _row_to_item(updated)


def delete_item(item_code: str, db_path: str | Path | None = None) -> dict[str, str]:
    """Delete an item by ItemCode."""
    existing = get_item(item_code, db_path=db_path)
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM Item WHERE ItemCode = ?", (existing.ItemCode,))
    return {"deleted": existing.ItemCode}


def get_station_summary(
    station_code: str | None = None, db_path: str | Path | None = None
) -> list[StationSummary]:
    """Return inventory counts and total quantity grouped by station_code."""
    sql = """
        SELECT
            station_code,
            COUNT(*) AS item_count,
            COALESCE(SUM(qty), 0) AS total_qty,
            SUM(CASE WHEN qty = 0 THEN 1 ELSE 0 END) AS out_of_stock_count
        FROM Item
    """
    params: list[object] = []
    if station_code:
        sql += " WHERE UPPER(station_code) = UPPER(?)"
        params.append(station_code.strip())
    sql += " GROUP BY station_code ORDER BY station_code"

    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [
        StationSummary(
            station_code=r["station_code"],
            item_count=r["item_count"],
            total_qty=r["total_qty"],
            out_of_stock_count=r["out_of_stock_count"],
        )
        for r in rows
    ]
