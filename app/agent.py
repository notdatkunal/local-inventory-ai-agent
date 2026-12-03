"""
Thin AI agent & Simple RAG layer over the shared `app.services.item_service`.

Reuses the exact same database logic and Pydantic models as the FastAPI REST API
with zero duplicated SQL. Keeps a single CPU-tuned Llama instance warm in RAM.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any, Literal

from app.db import init_db
from app.schemas import (
    AgentAskResponse,
    AgentToolTrace,
    InsufficientStockError,
    Item,
    ItemAlreadyExistsError,
    ItemCreate,
    ItemNotFoundError,
)
from app.services import item_service
from tool_service import DEFAULT_MODEL_PATH, LocalToolService

TOOL_SYSTEM_PROMPT = (
    "You are an inventory assistant connected to the Item database. "
    "When the user asks about items, stock quantities, stations, or wants to add/update stock, "
    "call the matching tool immediately with exact arguments instead of asking for confirmation. "
    "If no tool is needed, reply concisely."
)

RAG_MASTER_PROMPT = (
    "You are a precise inventory analyst. Answer the user's question ONLY using the "
    "Inventory Context provided below. Cite exact ItemCode, qty, and station_code values. "
    "If the answer is not in the context, say you do not have that data. Keep replies concise."
)

_STOPWORDS = {
    "the", "is", "are", "at", "in", "of", "for", "to", "a", "an", "and", "or",
    "what", "which", "how", "many", "much", "show", "me", "list", "all", "items",
    "item", "stock", "have", "we", "do", "give", "get", "check", "tell", "about",
}


def retrieve_rag_context(
    question: str,
    db_path: str | Path | None = None,
    top_k: int = 8,
) -> tuple[list[Item], str]:
    """
    Simple keyword + station + low-stock retriever over `item_service` (no vector DB required).
    Returns the selected Item rows and a compact context block for the RAG master prompt.
    """
    all_items = item_service.list_items(db_path=db_path)
    summaries = item_service.get_station_summary(db_path=db_path)

    q_lower = question.lower()
    tokens = [t for t in re.findall(r"[a-z0-9-]+", q_lower) if len(t) >= 2 and t not in _STOPWORDS]
    wants_low_stock = any(w in q_lower for w in ("low", "out of stock", "zero", "empty", "depleted", "reorder"))

    scored: list[tuple[int, Item]] = []
    for item in all_items:
        score = 0
        code_l = item.ItemCode.lower()
        station_l = item.station_code.lower()
        desc_l = item.ItemDesc.lower()

        if code_l in q_lower:
            score += 10
        if station_l in q_lower:
            score += 6
        for tok in tokens:
            if tok == code_l or tok == station_l:
                score += 5
            elif tok in desc_l:
                score += 3
        if wants_low_stock and item.qty <= 10:
            score += 4
        if score > 0:
            scored.append((score, item))

    if scored:
        scored.sort(key=lambda pair: (-pair[0], pair[1].ItemCode))
        selected = [it for _, it in scored[:top_k]]
    else:
        # Broad/summary question (e.g. "summarize inventory"): include compact full snapshot
        selected = all_items[: max(top_k, 20)]

    item_lines = [
        f"- {it.ItemCode} | {it.ItemDesc} | qty={it.qty} | station={it.station_code}"
        for it in selected
    ]
    summary_lines = [
        f"- {s.station_code}: {s.item_count} items, total_qty={s.total_qty}, out_of_stock={s.out_of_stock_count}"
        for s in summaries
    ]
    context = (
        "### Station Summary\n"
        + ("\n".join(summary_lines) or "(none)")
        + "\n\n### Retrieved Items\n"
        + ("\n".join(item_lines) or "(no matching items)")
    )
    return selected, context


class InventoryAgent:
    """Local AI agent supporting both Tool Calling and Simple RAG over `item_service`."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        db_path: str | Path | None = None,
    ) -> None:
        self.db_path = db_path
        init_db(db_path=self.db_path, seed=True)

        self._lock = threading.Lock()
        self.service = LocalToolService(
            model_path=model_path,
            system_prompt=TOOL_SYSTEM_PROMPT,
            n_ctx=2048,
        )
        self._register_inventory_tools()
        self.warmup_ms = self.service.warmup()

    def _register_inventory_tools(self) -> None:
        db_path = self.db_path

        @self.service.tool
        def list_items(
            station_code: str | None = None,
            query: str | None = None,
            max_qty: int | None = None,
        ) -> list[dict[str, Any]]:
            """List inventory items. Optional filters: station_code (e.g. STN-BLR), query keyword, max_qty for low stock."""
            max_qty_int = int(max_qty) if max_qty is not None else None
            items = item_service.list_items(
                station_code=station_code,
                query=query,
                max_qty=max_qty_int,
                db_path=db_path,
            )
            return [it.model_dump() for it in items]

        @self.service.tool
        def get_item(item_code: str) -> dict[str, Any]:
            """Get exact details (ItemCode, ItemDesc, qty, station_code) for one item by ItemCode."""
            try:
                return item_service.get_item(item_code, db_path=db_path).model_dump()
            except ItemNotFoundError as exc:
                return {"error": str(exc)}

        @self.service.tool
        def adjust_item_qty(item_code: str, delta: int) -> dict[str, Any]:
            """Add or deduct item stock quantity. Use positive delta to add, negative delta to deduct."""
            try:
                delta_int = int(delta)
                updated = item_service.adjust_item_qty(item_code, delta_int, db_path=db_path)
                return {
                    "status": "updated",
                    "ItemCode": updated.ItemCode,
                    "ItemDesc": updated.ItemDesc,
                    "station_code": updated.station_code,
                    "applied_delta": delta_int,
                    "new_qty": updated.qty,
                }
            except (ItemNotFoundError, InsufficientStockError, ValueError) as exc:
                return {"error": str(exc)}

        @self.service.tool
        def create_item(
            item_code: str,
            item_desc: str,
            qty: int,
            station_code: str,
        ) -> dict[str, Any]:
            """Create a new item in the inventory database."""
            try:
                created = item_service.create_item(
                    ItemCreate(
                        ItemCode=item_code,
                        ItemDesc=item_desc,
                        qty=int(qty),
                        station_code=station_code,
                    ),
                    db_path=db_path,
                )
                return created.model_dump()
            except (ItemAlreadyExistsError, ValueError) as exc:
                return {"error": str(exc)}

        @self.service.tool
        def get_station_summary(station_code: str | None = None) -> list[dict[str, Any]]:
            """Get item count, total quantity, and out-of-stock count grouped by station_code."""
            summaries = item_service.get_station_summary(
                station_code=station_code, db_path=db_path
            )
            return [s.model_dump() for s in summaries]

    def ask(
        self,
        question: str,
        mode: Literal["tool", "rag"] = "tool",
        fast: bool = False,
    ) -> AgentAskResponse:
        with self._lock:
            if mode == "rag":
                selected, context = retrieve_rag_context(question, db_path=self.db_path)
                user_prompt = f"{context}\n\n### Question\n{question}"
                res = self.service.complete(
                    system_prompt=RAG_MASTER_PROMPT,
                    user_prompt=user_prompt,
                    max_tokens=220,
                    temperature=0.0,
                )
                return AgentAskResponse(
                    mode="rag",
                    answer=res.content,
                    retrieved_items=selected,
                    latency_ms=round(res.latency_ms, 1),
                    tokens_per_sec=round(res.tokens_per_sec, 1),
                )

            res = (
                self.service.decide(question, execute=True)
                if fast
                else self.service.run(question)
            )
            traces = [
                AgentToolTrace(name=tc.name, arguments=tc.arguments, result=tc.result)
                for tc in res.tool_calls
            ]
            answer = res.content
            if not answer and traces:
                answer = f"Executed {len(traces)} tool call(s) (fast mode)."
            return AgentAskResponse(
                mode="tool",
                answer=answer,
                tool_calls=traces,
                latency_ms=round(res.latency_ms, 1),
                tokens_per_sec=round(res.tokens_per_sec, 1),
            )


_agent_instance: InventoryAgent | None = None
_agent_init_lock = threading.Lock()


def get_inventory_agent() -> InventoryAgent:
    """Lazy singleton so FastAPI starts instantly and keeps one warm model in RAM."""
    global _agent_instance
    if _agent_instance is None:
        with _agent_init_lock:
            if _agent_instance is None:
                _agent_instance = InventoryAgent()
    return _agent_instance
