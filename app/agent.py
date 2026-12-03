"""
Thin AI agent & Simple RAG layer over the shared `app.services.item_service`.

Reuses the exact same database logic and Pydantic models as the FastAPI REST API
with zero duplicated SQL. Keeps a single CPU-tuned Llama instance warm in RAM,
retains `last_items` in session state for follow-up exports (Email/Excel/PDF),
enforces deterministic argument grounding against small-model hallucinations,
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
from tool_service import DEFAULT_MODEL_PATH, LocalToolService, ToolCall

TOOL_SYSTEM_PROMPT = (
    "You are an inventory assistant connected to the Item database.\n"
    "Rules:\n"
    "1. Call a tool ONLY when the user asks to view, list, search, filter, summarize, create, or update inventory.\n"
    "2. NEVER invent station codes, item codes, numbers, or keywords that the user did not mention.\n"
    "3. For greetings, feedback, complaints, or unclear follow-ups (e.g. 'hi', 'thanks', 'that looks wrong'), "
    "reply briefly in plain text WITHOUT calling any tool.\n"
    "4. To list ALL items with no filter, call list_items with empty arguments {}.\n"
    "5. For list_items quantity filters, set both qty_op and qty_value: "
    "'>' for above/more than/greater than, '>=' for at least/or more, "
    "'<' for less than/below/under, '<=' for at most, '=' with 0 for out of stock items."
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

_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_ZERO_STOCK_PHRASES = ("out of stock", "no stock", "empty", "zero", "depleted", "none left")


def _number_in_question(value: int, q_lower: str) -> bool:
    if re.search(rf"(?<!\d){abs(value)}(?!\d)", q_lower):
        return True
    if value == 0 and any(p in q_lower for p in _ZERO_STOCK_PHRASES):
        return True
    for word, num in _NUMBER_WORDS.items():
        if num == abs(value) and re.search(rf"\b{word}\b", q_lower):
            return True
    return False


def _find_ungrounded_args(question: str, call: ToolCall) -> list[str]:
    """
    Deterministic harness guardrail: reject tool calls where the 1.5B model
    hallucinated station codes, item codes, keywords, or numbers absent from the prompt.
    """
    q_lower = question.lower()
    ungrounded: list[str] = []
    args = call.arguments

    station = args.get("station_code")
    if isinstance(station, str) and station.strip():
        s_clean = station.strip().lower()
        short = s_clean.removeprefix("stn-")
        if s_clean not in q_lower and (not short or not re.search(rf"\b{re.escape(short)}\b", q_lower)):
            ungrounded.append(f"station_code={station!r}")

    item_code = args.get("item_code")
    if isinstance(item_code, str) and item_code.strip():
        if item_code.strip().lower() not in q_lower:
            ungrounded.append(f"item_code={item_code!r}")

    query = args.get("query")
    if isinstance(query, str) and query.strip():
        q_terms = [t for t in re.findall(r"[a-z0-9-]+", query.lower()) if len(t) >= 2]
        if q_terms and not any(term in q_lower for term in q_terms):
            ungrounded.append(f"query={query!r}")

    qty_val = args.get("qty_value")
    if qty_val is not None:
        try:
            if not _number_in_question(int(qty_val), q_lower):
                ungrounded.append(f"qty_value={qty_val!r}")
        except (TypeError, ValueError):
            ungrounded.append(f"qty_value={qty_val!r}")

    return ungrounded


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
                str | None, "Station code mentioned by user, e.g. STN-BLR, STN-DEL, STN-MUM, STN-HYD"
            ] = None,
            qty_op: Annotated[
                Literal[">", ">=", "<", "<=", "="] | None,
                "Qty comparison: '>' (above/more/greater than), '>=' (at least), '<' (less than/below/under), '<=' (at most), '=' (exact / out of stock)",
            ] = None,
            qty_value: Annotated[
                int | None,
                "Numeric quantity threshold from user (use 0 with qty_op='=' for out of stock)",
            ] = None,
            query: Annotated[
                str | None, "Optional keyword mentioned by user to search ItemCode or ItemDesc"
            ] = None,
        ) -> list[dict[str, Any]]:
            """List all items (call with {}) or filter items by station_code, quantity comparison (including out-of-stock qty=0), or keyword."""
            clean_station = station_code.strip() if isinstance(station_code, str) and station_code.strip() else None
            clean_query = query.strip() if isinstance(query, str) and query.strip() else None

            min_qty: int | None = None
            min_qty_exclusive = False
            max_qty: int | None = None
            max_qty_exclusive = False

            if qty_value is not None:
                val = int(qty_value)
                op = (qty_op or ">=").strip()
                if op == ">":
                    min_qty, min_qty_exclusive = val, True
                elif op == ">=":
                    min_qty, min_qty_exclusive = val, False
                elif op == "<":
                    max_qty, max_qty_exclusive = val, True
                elif op == "<=":
                    max_qty, max_qty_exclusive = val, False
                elif op == "=":
                    min_qty, max_qty = val, val

            items = item_service.list_items(
                station_code=clean_station,
                query=clean_query,
                min_qty=min_qty,
                min_qty_exclusive=min_qty_exclusive,
                max_qty=max_qty,
                max_qty_exclusive=max_qty_exclusive,
                db_path=db_path,
            )
            self.last_items = items
            return [it.model_dump() for it in items]

        @self.service.tool
        def get_item(
            item_code: Annotated[str, "Exact ItemCode mentioned by user, e.g. ITM-101"],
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
                str | None, "Optional station code filter mentioned by user, e.g. STN-BLR"
            ] = None,
        ) -> list[dict[str, Any]]:
            """Get aggregate station-level summary totals (SKU count and total units). Only use when user asks for a station summary, not to list individual items."""
            clean_station = station_code.strip() if isinstance(station_code, str) and station_code.strip() else None
            summaries = item_service.get_station_summary(
                station_code=clean_station, db_path=db_path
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

            if fast:
                res = self.service.decide(question, execute=False)
                valid_calls: list[ToolCall] = []
                blocked_reasons: list[str] = []
                for tc in res.tool_calls:
                    ungrounded = _find_ungrounded_args(question, tc)
                    if ungrounded:
                        blocked_reasons.append(", ".join(ungrounded))
                    else:
                        tc.result = self.service.execute_tool(tc)
                        valid_calls.append(tc)

                if res.tool_calls and not valid_calls:
                    return AgentAskResponse(
                        mode="tool",
                        answer=(
                            "I didn't run a query because that didn't look like a specific inventory filter. "
                            "Tell me the station code, item code, or quantity condition you want to check."
                        ),
                        tool_calls=[],
                        retrieved_items=[],
                        latency_ms=round(res.latency_ms, 1),
                        tokens_per_sec=round(res.tokens_per_sec, 1),
                    )

                traces = [
                    AgentToolTrace(name=tc.name, arguments=tc.arguments, result=tc.result)
                    for tc in valid_calls
                ]
                formatted_answer, collected_items = _format_fast_tool_answer(traces)
                answer = formatted_answer if traces else res.content
                return AgentAskResponse(
                    mode="tool",
                    answer=answer,
                    tool_calls=traces,
                    retrieved_items=collected_items,
                    latency_ms=round(res.latency_ms, 1),
                    tokens_per_sec=round(res.tokens_per_sec, 1),
                )

            res = self.service.run(question)
            traces = [
                AgentToolTrace(name=tc.name, arguments=tc.arguments, result=tc.result)
                for tc in res.tool_calls
            ]
            formatted_answer, collected_items = _format_fast_tool_answer(traces)
            return AgentAskResponse(
                mode="tool",
                answer=res.content or formatted_answer,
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
