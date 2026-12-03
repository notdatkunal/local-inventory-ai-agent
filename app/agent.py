"""
Thin AI agent & Simple RAG layer over the shared `app.services.item_service`.

Reuses the exact same database logic and Pydantic models as the FastAPI REST API
with zero duplicated SQL. Keeps a single CPU-tuned Llama instance warm in RAM,
retains `last_items` in session state for follow-up exports (Email/Excel/PDF),
and deterministically formats structured tool output in fast 1-hop mode.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Annotated, Any, Literal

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
    "When the user asks for items by station, quantity threshold, search keyword, item code, "
    "station summary, or stock updates, call the matching tool immediately with exact arguments. "
    "For 'above X' / 'more than X' / 'greater than X', use qty_above=X. "
    "For 'at least X' / 'X or more', use qty_at_least=X. "
    "For 'out of stock' use max_qty=0. "
    "If the user is just greeting or chatting without asking about inventory, reply concisely without calling any tool."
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


def format_items_table(items: list[Item]) -> str:
    """Deterministically format Item rows as a Markdown table (zero LLM hallucination)."""
    if not items:
        return "No matching items found."
    lines = [
        f"Found {len(items)} item(s):",
        "| ItemCode | ItemDesc | qty | station_code |",
        "| :--- | :--- | ---: | :--- |",
    ]
    for it in items:
        lines.append(f"| {it.ItemCode} | {it.ItemDesc} | {it.qty} | {it.station_code} |")
    return "\n".join(lines)


def _format_fast_tool_answer(traces: list[AgentToolTrace]) -> tuple[str, list[Item]]:
    """Build a crisp deterministic reply from executed tool calls in 1-hop fast mode."""
    parts: list[str] = []
    collected_items: list[Item] = []

    for tc in traces:
        res = tc.result
        if isinstance(res, dict) and "error" in res:
            parts.append(f"Error ({tc.name}): {res['error']}")
        elif tc.name == "list_items" and isinstance(res, list):
            items = [Item(**row) for row in res]
            collected_items.extend(items)
            parts.append(format_items_table(items))
        elif tc.name == "get_item" and isinstance(res, dict) and "ItemCode" in res:
            item = Item(**res)
            collected_items.append(item)
            parts.append(format_items_table([item]))
        elif tc.name == "adjust_item_qty" and isinstance(res, dict) and "new_qty" in res:
            parts.append(
                f"Updated {res['ItemCode']} ({res['ItemDesc']}) at {res['station_code']}: "
                f"applied delta {res['applied_delta']:+d}, new qty = {res['new_qty']}."
            )
        elif tc.name == "create_item" and isinstance(res, dict) and "ItemCode" in res:
            item = Item(**res)
            collected_items.append(item)
            parts.append(
                f"Created {item.ItemCode} ({item.ItemDesc}) at {item.station_code} with qty = {item.qty}."
            )
        elif tc.name == "get_station_summary" and isinstance(res, list):
            if not res:
                parts.append("No matching stations found.")
            else:
                lines = [
                    "| station_code | item_count | total_qty | out_of_stock_count |",
                    "| :--- | ---: | ---: | ---: |",
                ]
                for s in res:
                    lines.append(
                        f"| {s['station_code']} | {s['item_count']} | {s['total_qty']} | {s['out_of_stock_count']} |"
                    )
                parts.append("\n".join(lines))
        else:
            parts.append(str(res))

    return "\n\n".join(parts), collected_items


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
        self.last_items: list[Item] = []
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
            station_code: Annotated[
                str | None, "Station code filter, e.g. STN-BLR, STN-DEL, STN-MUM, STN-HYD"
            ] = None,
            qty_above: Annotated[
                int | None,
                "Strict > filter: only items with qty strictly greater than this number ('above', 'more than', 'greater than')",
            ] = None,
            qty_at_least: Annotated[
                int | None,
                "Inclusive >= filter: only items with qty >= this number ('at least', 'or more')",
            ] = None,
            max_qty: Annotated[
                int | None,
                "Inclusive <= filter: only items with qty <= this number ('at most', 'low stock', 'out of stock' = 0)",
            ] = None,
            query: Annotated[
                str | None, "Optional keyword search in ItemCode or ItemDesc"
            ] = None,
        ) -> list[dict[str, Any]]:
            """List or filter inventory items by station_code, quantity thresholds, or keyword."""
            min_qty: int | None = None
            min_qty_exclusive = False
            if qty_above is not None:
                min_qty = int(qty_above)
                min_qty_exclusive = True
            elif qty_at_least is not None:
                min_qty = int(qty_at_least)
                min_qty_exclusive = False

            max_qty_int = int(max_qty) if max_qty is not None else None
            items = item_service.list_items(
                station_code=station_code,
                query=query,
                min_qty=min_qty,
                min_qty_exclusive=min_qty_exclusive,
                max_qty=max_qty_int,
                db_path=db_path,
            )
            self.last_items = items
            return [it.model_dump() for it in items]

        @self.service.tool
        def get_item(
            item_code: Annotated[str, "Exact ItemCode, e.g. ITM-101"],
        ) -> dict[str, Any]:
            """Get exact details (ItemCode, ItemDesc, qty, station_code) for one item by ItemCode."""
            try:
                item = item_service.get_item(item_code, db_path=db_path)
                self.last_items = [item]
                return item.model_dump()
            except ItemNotFoundError as exc:
                return {"error": str(exc)}

        @self.service.tool
        def adjust_item_qty(
            item_code: Annotated[str, "Exact ItemCode, e.g. ITM-101"],
            delta: Annotated[int, "Quantity change: positive to add stock, negative to deduct"],
        ) -> dict[str, Any]:
            """Add or deduct item stock quantity."""
            try:
                delta_int = int(delta)
                updated = item_service.adjust_item_qty(item_code, delta_int, db_path=db_path)
                self.last_items = [updated]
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
            item_code: Annotated[str, "Unique ItemCode, e.g. ITM-501"],
            item_desc: Annotated[str, "Human-readable item description"],
            qty: Annotated[int, "Initial stock quantity (>= 0)"],
            station_code: Annotated[str, "Station code, e.g. STN-BLR"],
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
                self.last_items = [created]
                return created.model_dump()
            except (ItemAlreadyExistsError, ValueError) as exc:
                return {"error": str(exc)}

        @self.service.tool
        def get_station_summary(
            station_code: Annotated[
                str | None, "Optional station code filter, e.g. STN-BLR"
            ] = None,
        ) -> list[dict[str, Any]]:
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
                self.last_items = selected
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

            formatted_answer, collected_items = _format_fast_tool_answer(traces)
            if fast and traces:
                answer = formatted_answer
            else:
                answer = res.content or formatted_answer

            return AgentAskResponse(
                mode="tool",
                answer=answer,
                tool_calls=traces,
                retrieved_items=collected_items,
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
