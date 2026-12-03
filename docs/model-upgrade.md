# Model Upgrade Decision: Qwen2.5-1.5B → Qwen2.5-3B

**Date:** 2026-12-04  
**Status:** Accepted  
**Default Model:** `models/qwen2.5-3b-instruct-q4_k_m.gguf` (fallback: `models/qwen2.5-1.5b-instruct-q4_k_m.gguf`, overridable via `INVENTORY_MODEL_PATH`)

---

## 1. Context

We initially started with `Qwen2.5-1.5B-Instruct (Q4_K_M)` (~1.04 GB) to minimize CPU latency on this machine (Intel Core i5-10310U, 4 physical cores / 8 threads, AVX2 + FMA, 16 GB RAM, CPU-only).

While `1.5B` achieved **100%** accuracy on structured, explicit prompts (e.g., *"Show me items from STN-BLR with qty above 10"*), live interactive testing via [`app/chat.py`](../app/chat.py) exposed clear reliability ceilings on realistic end-user phrasing and multi-turn follow-ups.

---

## 2. Failure Modes Observed on 1.5B During Live Testing

1. **Refusal on casual / terse prompts:**
   * `"what items do we have here"` → asked clarifying questions instead of calling `list_items({})`.
   * `"0 qty ?"` → refused to query unless the user also named a station code.
   * `"what items do i have now"` → intermittently skipped tool calling.
2. **Dropped context on multi-turn follow-ups:**
   * Turn 1: `"Show all items at STN-BLR"` → Turn 2: `"only above 12"`
   * Even with native ChatML `<tool_call>` / `<tool_response>` history, `1.5B` emitted `list_items(qty_op=">", qty_value=12)` and **dropped `station_code="STN-BLR"`**, returning 7 items across all 4 stations instead of only `ITM-101`.
3. **Tool routing collisions:**
   * Having `get_station_summary` alongside `list_items` caused `"all station codes with qty 0"` to route to `get_station_summary` instead of filtering items with `qty = 0`.

---

## 3. Changes Made Alongside the Upgrade

Before judging the model alone, we first fixed the harness and tool design in [`app/agent.py`](../app/agent.py) and [`tool_service.py`](../tool_service.py):

1. **Trimmed overlapping tools:** Narrowed the LLM tool surface to 3 distinct, non-overlapping tools (`list_items`, `get_item`, `adjust_item_qty`), keeping `get_station_summary` and `create_item` in [`item_service.py`](../app/services/item_service.py) / [`api.py`](../app/api.py) for REST.
2. **Added rolling 3-turn native ChatML memory:** Prior tool turns are stored as compact `<tool_call>` + `<tool_response>` blocks so follow-ups preserve filter context and model tool-calling behavior (critical for Phase 2 exports like *"now export those to Excel/PDF/email"*).
3. **Added deterministic grounding guardrail:** `_find_ungrounded_args` blocks hallucinated `station_code`, `item_code`, `query`, or numeric arguments not present in the user's message or recent history.
4. **Upgraded default model to `Qwen2.5-3B-Instruct (Q4_K_M)`** (~1.95 GB).

---

## 4. Apples-to-Apples Benchmark (Same Code, Prompt & Hardware)

Evaluated via `.venv/bin/python -m tests.eval_agent --model <path>` on **22 golden cases** (Intel i5-10310U, `n_threads=4`, `n_threads_batch=4`, `flash_attn=False`, fast 1-hop deterministic table mode):

| Metric | `qwen2.5-1.5b-instruct-q4_k_m.gguf` | `qwen2.5-3b-instruct-q4_k_m.gguf` |
| :--- | :---: | :---: |
| **Disk / RAM Footprint** | ~1.04 GB | ~1.95 GB |
| **Overall Eval Score** | **17 / 22 (77.3%)** | **22 / 22 (100.0%)** |
| **Use Case 1 Explicit Queries (8 cases)** | 8 / 8 (100%) | 8 / 8 (100%) |
| **Casual / Terse Prompts (`0 qty ?`, `what items do we have here`, `what items do i have now`)** | 0 / 3 (0%) | **3 / 3 (100%)** |
| **Multi-Turn Follow-Ups (`STN-BLR` → `only above 12`, `STN-DEL` → `now less than 10`)** | 0 / 2 (0%) *(dropped station)* | **2 / 2 (100%)** *(kept station)* |
| **Restraint / Non-Tool Prompts (3 cases)** | 3 / 3 (100%) | 3 / 3 (100%) |
| **Avg Latency (1-hop fast mode)** | **2,064 ms** (p95: 2,895 ms) | **3,817 ms** (p95: 6,218 ms) |

---

## 5. Decision & Tradeoffs

* **Why we accept the +1.75s latency tradeoff:** A ~3.8s response that is **100% accurate** on casual human phrasing and multi-turn refinements is dramatically better UX than a ~2.1s response that forces the user to rephrase 1 in 4 queries or silently drops a station filter.
* **Memory headroom:** At ~1.95 GB quantized (`Q4_K_M`), `3B` still fits comfortably inside this laptop's 16 GB RAM (~7+ GB available).
* **How to switch models anytime without code changes:**

```bash
# Run eval or chat with 3B (default)
.venv/bin/python -m tests.eval_agent

# Temporarily switch back to 1.5B for ultra-low-latency / structured-only callers
INVENTORY_MODEL_PATH=models/qwen2.5-1.5b-instruct-q4_k_m.gguf .venv/bin/python -m app.chat
```
