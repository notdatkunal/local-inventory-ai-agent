"""
Thin AI agent & Simple RAG layer over the shared `app.services.item_service`.

Reuses the exact same database logic and Pydantic models as the FastAPI REST API
with zero duplicated SQL. Keeps a single CPU-tuned Llama instance warm in RAM,
retains short rolling conversation memory + `last_items` for follow-up queries
and exports, enforces deterministic argument grounding against hallucinations,
and deterministically formats structured tool output in fast 1-hop mode.
"""

from __future__ import annotations

import json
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
    ItemNotFoundError,
)
from app.services import item_service
from tool_service import LocalToolService, ToolCall, resolve_default_model_path

MAX_HISTORY_TURNS = 3

TOOL_SYSTEM_PROMPT = (
    "You are an inventory assistant connected to the SQLite Item database.\n"
    "Rules:\n"
    "1. Call list_items immediately whenever the user asks what items we have, asks where a part/product is, checks a product/item, or names any part or equipment—even with terse wording.\n"
    "2. To list all items across all stations, call list_items with empty arguments {}.\n"
    "3. Whenever the user mentions an ItemCode OR any part/product description words (even short 1-3 word phrases), pass those words to list_items(query=...).\n"
    "4. For quantity filters on list_items, set qty_op and qty_value: "
    "'>' for above/more/greater than, '>=' for at least, '<' for less/below/under, '<=' for at most, '=' for exact quantity or out-of-stock.\n"
    "5. If the user narrows a previous station query in a follow-up (e.g. filtering by quantity after viewing a station), keep that station_code.\n"
    "6. NEVER invent station codes, item codes, numbers, or keywords absent from the user's message or recent chat history.\n"
    "7. For pure greetings, acknowledgements, feedback, complaints (e.g. saying output looks wrong or inaccurate), or meta questions with no item/part mentioned, reply briefly in plain English WITHOUT calling any tool."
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
_NON_STATION_WORDS = {"all", "any", "here", "none", "null", "everywhere", "current"}


def _number_in_text(value: int, text_lower: str) -> bool:
    if re.search(rf"(?<!\d){abs(value)}(?!\d)", text_lower):
        return True
    if value == 0 and any(p in text_lower for p in _ZERO_STOCK_PHRASES):
        return True
    for word, num in _NUMBER_WORDS.items():
        if num == abs(value) and re.search(rf"\b{word}\b", text_lower):
            return True
    return False


def _find_ungrounded_args(
    question: str,
    call: ToolCall,
    history: list[str] | None = None,
) -> list[str]:
    """
    Deterministic harness guardrail: reject tool calls where the model
    hallucinated station codes, item codes, keywords, or numbers absent from
    both the current prompt and recent conversation context.
    """
    context_parts = [question]
    if history:
        context_parts.extend(history)
    ctx_lower = " ".join(context_parts).lower()
    q_lower = question.lower()

    ungrounded: list[str] = []
    args = call.arguments

    station = args.get("station_code")
    if isinstance(station, str) and station.strip():
        s_clean = station.strip().lower()
        short = s_clean.removeprefix("stn-")
        if s_clean not in ctx_lower and (not short or not re.search(rf"\b{re.escape(short)}\b", ctx_lower)):
            ungrounded.append(f"station_code={station!r}")

    item_code = args.get("item_code")
    if isinstance(item_code, str) and item_code.strip():
        if item_code.strip().lower() not in ctx_lower:
            ungrounded.append(f"item_code={item_code!r}")

    query = args.get("query")
    if isinstance(query, str) and query.strip():
        q_terms = [t for t in re.findall(r"[a-z0-9-]+", query.lower()) if len(t) >= 2]
        if q_terms and not any(term in q_lower for term in q_terms):
            ungrounded.append(f"query={query!r}")

    qty_val = args.get("qty_value")
    if qty_val is not None:
        try:
            if not _number_in_text(int(qty_val), ctx_lower):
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


def _format_turn_for_memory(
    question: str, traces: list[AgentToolTrace], fallback_text: str
) -> str:
    """
    Format a completed turn in native Qwen2.5 ChatML so Turn N+1 sees real
    <tool_call>/<tool_response> examples (preserving tool-calling behavior)
    while keeping the response payload compact inside n_ctx.
    """
    if not traces:
        return (
            f"<|im_start|>user\n{question}<|im_end|>\n"
            f"<|im_start|>assistant\n{fallback_text[:180]}<|im_end|>\n"
        )

    tool_call_blocks: list[str] = []
    tool_resp_blocks: list[str] = []
    summaries: list[str] = []
    for tc in traces:
        payload = json.dumps({"name": tc.name, "arguments": tc.arguments}, ensure_ascii=False)
        tool_call_blocks.append(f"<tool_call>\n{payload}\n</tool_call>")
        res = tc.result
        if tc.name == "list_items" and isinstance(res, list):
            compact = {"count": len(res), "codes": [r["ItemCode"] for r in res[:6]]}
            summaries.append(f"Shown {len(res)} item(s).")
        elif tc.name == "get_item" and isinstance(res, dict):
            compact = res
            summaries.append(f"Shown item {res.get('ItemCode', '')}.")
        elif tc.name == "adjust_item_qty" and isinstance(res, dict):
            compact = res
            summaries.append(f"Updated {res.get('ItemCode', '')} qty to {res.get('new_qty', '')}.")
        else:
            compact = {"ok": True}
            summaries.append("Done.")
        tool_resp_blocks.append(
            f"<tool_response>\n{json.dumps(compact, ensure_ascii=False)}\n</tool_response>"
        )

    calls_str = "\n".join(tool_call_blocks)
    resps_str = "\n".join(tool_resp_blocks)
    summary_str = " ".join(summaries)
    return (
        f"<|im_start|>user\n{question}<|im_end|>\n"
        f"<|im_start|>assistant\n{calls_str}<|im_end|>\n"
        f"<|im_start|>user\n{resps_str}<|im_end|>\n"
        f"<|im_start|>assistant\n{summary_str}<|im_end|>\n"
    )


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
        model_path: str | Path | None = None,
        db_path: str | Path | None = None,
    ) -> None:
        self.db_path = db_path
        init_db(db_path=self.db_path, seed=True)

        self._lock = threading.Lock()
        self.last_items: list[Item] = []
        self.history: list[str] = []
        resolved_model = Path(model_path) if model_path is not None else resolve_default_model_path()
        self.service = LocalToolService(
            model_path=resolved_model,
            system_prompt=TOOL_SYSTEM_PROMPT,
            n_ctx=2048,
        )
        self._register_inventory_tools()
        self.warmup_ms = self.service.warmup()

    def reset_history(self) -> None:
        """Clear rolling chat memory and cached last_items."""
        with self._lock:
            self.history.clear()
            self.last_items = []

    def _record_turn(self, turn_block: str) -> None:
        self.history.append(turn_block)
        if len(self.history) > MAX_HISTORY_TURNS:
            self.history = self.history[-MAX_HISTORY_TURNS:]

    def _register_inventory_tools(self) -> None:
        db_path = self.db_path

        @self.service.tool
        def list_items(
            station_code: Annotated[
                str | None, "Optional station code; omit unless the user explicitly names a station"
            ] = None,
            qty_op: Annotated[
                Literal[">", ">=", "<", "<=", "="] | None,
                "Qty operator: '>' (above/more), '>=' (at least), '<' (less/below/under), '<=' (at most), '=' (exact or out of stock)",
            ] = None,
            qty_value: Annotated[
                int | None,
                "Numeric qty threshold (use 0 with '=' for out of stock)",
            ] = None,
            query: Annotated[
                str | None, "Optional ItemCode or part/product description words from the user"
            ] = None,
            **extra: Any,
        ) -> list[dict[str, Any]]:
            """List all items (call with {}) or search/filter items by ItemCode, description keyword, station_code, or quantity."""
            clean_station = station_code.strip() if isinstance(station_code, str) and station_code.strip() else None
            if clean_station and clean_station.lower() in _NON_STATION_WORDS:
                clean_station = None
            raw_query = query or extra.get("item_code")
            clean_query = raw_query.strip() if isinstance(raw_query, str) and raw_query.strip() else None

            min_qty: int | None = None
            min_qty_exclusive = False
            max_qty: int | None = None
            max_qty_exclusive = False

            if qty_value is not None:
                val = int(qty_value)
                op = (qty_op or "=").strip()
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
        def adjust_item_qty(
            item_code: Annotated[str, "Exact ItemCode, e.g. ITM-101"],
            delta: Annotated[int, "Stock change: positive to add, negative to deduct"],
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

    def ask(
        self,
        question: str,
        mode: Literal["tool", "rag"] = "tool",
        fast: bool = False,
        use_history: bool = True,
    ) -> AgentAskResponse:
        with self._lock:
            active_history = self.history if use_history else None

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
                if use_history:
                    self._record_turn(_format_turn_for_memory(question, [], res.content))
                return AgentAskResponse(
                    mode="rag",
                    answer=res.content,
                    retrieved_items=selected,
                    latency_ms=round(res.latency_ms, 1),
                    tokens_per_sec=round(res.tokens_per_sec, 1),
                )

            if fast:
                res = self.service.decide(question, execute=False, history=active_history)
                valid_calls: list[ToolCall] = []
                for tc in res.tool_calls:
                    if _find_ungrounded_args(question, tc, history=active_history):
                        continue
                    tc.result = self.service.execute_tool(tc)
                    valid_calls.append(tc)

                if res.tool_calls and not valid_calls:
                    fallback = (
                        "I didn't run a query because that didn't look like a specific inventory filter. "
                        "Tell me the station code, item code, or quantity condition you want to check."
                    )
                    if use_history:
                        self._record_turn(_format_turn_for_memory(question, [], fallback))
                    return AgentAskResponse(
                        mode="tool",
                        answer=fallback,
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
                if use_history:
                    self._record_turn(_format_turn_for_memory(question, traces, answer))
                return AgentAskResponse(
                    mode="tool",
                    answer=answer,
                    tool_calls=traces,
                    retrieved_items=collected_items,
                    latency_ms=round(res.latency_ms, 1),
                    tokens_per_sec=round(res.tokens_per_sec, 1),
                )

            res = self.service.run(question, history=active_history)
            traces = [
                AgentToolTrace(name=tc.name, arguments=tc.arguments, result=tc.result)
                for tc in res.tool_calls
            ]
            formatted_answer, collected_items = _format_fast_tool_answer(traces)
            answer = res.content or formatted_answer
            if use_history:
                self._record_turn(_format_turn_for_memory(question, traces, answer))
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
