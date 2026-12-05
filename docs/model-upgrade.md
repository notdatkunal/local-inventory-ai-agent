# Model upgrade from Qwen2.5-1.5B to Qwen2.5-3B

* Date: 2026-12-04
* Status: Accepted
* Default model: `models/qwen2.5-3b-instruct-q4_k_m.gguf` (falls back to `models/qwen2.5-1.5b-instruct-q4_k_m.gguf` if absent, overridable via `INVENTORY_MODEL_PATH`)

## 1. Context

We started with `qwen2.5-1.5b-instruct-q4_k_m.gguf` (1.04 GB) to keep CPU latency low on an Intel Core i5-10310U (4 physical cores, 8 logical threads, AVX2 and FMA, 16 GB RAM, CPU only).

The 1.5B model passed 100% of explicit prompts such as `"Show me items from STN-BLR with qty above 10"`. Interactive testing in [`app/chat.py`](../app/chat.py) exposed consistent failures on casual phrasing and multi-turn follow-up queries.

## 2. Failures observed on 1.5B during live testing

1. Terse prompts caused refusals.
   * `"what items do we have here"` caused the model to ask clarifying questions instead of calling `list_items({})`.
   * `"0 qty ?"` caused the model to refuse unless the user also named a station code.
   * `"what items do i have now"` skipped tool calling on several runs.
2. Multi-turn follow-ups dropped prior station filters.
   * After `"Show all items at STN-BLR"`, the follow-up `"only above 12"` emitted `list_items(qty_op=">", qty_value=12)` without `station_code="STN-BLR"`, returning 7 items across all 4 stations instead of only `ITM-101`.
3. Overlapping tool descriptions caused routing collisions.
   * Exposing `get_station_summary` alongside `list_items` caused `"all station codes with qty 0"` to call `get_station_summary` instead of filtering items where `qty = 0`.

## 3. Changes made alongside the upgrade

Before switching models, we tightened the agent wrapper and tool definitions in [`app/agent.py`](../app/agent.py) and [`tool_service.py`](../tool_service.py):

1. We narrowed the LLM tool list to non-overlapping tools (`list_items` and `adjust_item_qty` for the current agent; `get_station_summary` and `create_item` remain in [`item_service.py`](../app/services/item_service.py) and [`api.py`](../app/api.py) for REST).
2. We added rolling 3-turn memory stored as compact native ChatML `<tool_call>` and `<tool_response>` blocks so follow-up turns preserve filter state.
3. We added `_find_ungrounded_args` to reject fabricated `station_code`, `item_code`, `query`, or numeric arguments absent from the user message and recent chat history.
4. We changed the default model to `qwen2.5-3b-instruct-q4_k_m.gguf` (1.95 GB).

## 4. Benchmark on the same code, prompt, and hardware

Both models ran through `.venv/bin/python -m tests.eval_agent --model <path>` on the same 22 cases (Intel i5-10310U, `n_threads=4`, `n_threads_batch=4`, `flash_attn=False`, 1-hop fast table mode):

| Metric | `qwen2.5-1.5b-instruct-q4_k_m.gguf` | `qwen2.5-3b-instruct-q4_k_m.gguf` |
| :--- | :---: | :---: |
| File size on disk | 1.04 GB | 1.95 GB |
| Overall evaluation score | 17 / 22 (77.3%) | 22 / 22 (100.0%) |
| Explicit station and quantity queries (8 cases) | 8 / 8 (100%) | 8 / 8 (100%) |
| Casual and terse prompts (`0 qty ?`, `what items do we have here`, `what items do i have now`) | 0 / 3 (0%) | 3 / 3 (100%) |
| Multi-turn follow-ups (`STN-BLR` then `only above 12`, `STN-DEL` then `now less than 10`) | 0 / 2 (0%, dropped station) | 2 / 2 (100%, kept station) |
| Non-tool restraint prompts (3 cases) | 3 / 3 (100%) | 3 / 3 (100%) |
| Average latency in 1-hop fast mode | 2,064 ms (p95 2,895 ms) | 3,817 ms (p95 6,218 ms) |

## 5. Decision and tradeoffs

We accepted the extra 1.75 seconds of average latency to raise accuracy from 77.3% to 100.0%. A 3.8-second response that answers casual prompts and keeps multi-turn filters is more usable than a 2.1-second response that fails 5 of 22 queries or drops the station filter.

At 1.95 GB in `Q4_K_M`, the 3B model fits within this laptop's 16 GB RAM (over 7 GB available).

You can switch models without changing code:

```bash
# Run evaluation or chat with the default 3B model
.venv/bin/python -m tests.eval_agent

# Switch to 1.5B for lower latency on structured callers
INVENTORY_MODEL_PATH=models/qwen2.5-1.5b-instruct-q4_k_m.gguf .venv/bin/python -m app.chat
```
