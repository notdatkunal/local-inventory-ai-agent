"""
Automated Eval Harness for InventoryAgent (Use Case 1 + casual phrasing + multi-turn memory).

Supports `--model <path>` to benchmark models (e.g. Qwen2.5-1.5B vs Qwen2.5-3B)
side-by-side on the exact same golden suite against a fresh temp SQLite DB.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from app.agent import InventoryAgent

ALL_12_CODES = [
    "ITM-101", "ITM-102", "ITM-103",
    "ITM-201", "ITM-202", "ITM-203",
    "ITM-301", "ITM-302", "ITM-303",
    "ITM-401", "ITM-402", "ITM-403",
]


@dataclass(frozen=True)
class EvalCase:
    name: str
    prompt: str
    expected_tool: str | None
    expected_codes: list[str] | None = None
    check_last_items: bool = False
    setup_prompts: tuple[str, ...] = ()


GOLDEN_CASES: list[EvalCase] = [
    # --- Use Case 1: Station + Qty Above / At Least ---
    EvalCase(
        name="uc1_blr_above_10",
        prompt="Show me items from STN-BLR with qty above 10",
        expected_tool="list_items",
        expected_codes=["ITM-101", "ITM-102"],
        check_last_items=True,
    ),
    EvalCase(
        name="uc1_blr_strict_above_12",
        prompt="List items at STN-BLR with quantity strictly above 12",
        expected_tool="list_items",
        expected_codes=["ITM-101"],
        check_last_items=True,
    ),
    EvalCase(
        name="uc1_del_greater_than_20",
        prompt="Give me all items in STN-DEL having qty greater than 20",
        expected_tool="list_items",
        expected_codes=["ITM-201"],
        check_last_items=True,
    ),
    EvalCase(
        name="uc1_mum_more_than_10",
        prompt="Items from STN-MUM with qty more than 10",
        expected_tool="list_items",
        expected_codes=["ITM-301", "ITM-303"],
        check_last_items=True,
    ),
    EvalCase(
        name="uc1_hyd_lowercase_above_5",
        prompt="Which items at stn-hyd have quantity above 5?",
        expected_tool="list_items",
        expected_codes=["ITM-401", "ITM-402"],
        check_last_items=True,
    ),
    EvalCase(
        name="uc1_hyd_above_200_empty",
        prompt="Show items at STN-HYD with qty above 200",
        expected_tool="list_items",
        expected_codes=[],
        check_last_items=True,
    ),
    EvalCase(
        name="uc1_blr_at_least_12",
        prompt="List items from STN-BLR with qty at least 12",
        expected_tool="list_items",
        expected_codes=["ITM-101", "ITM-102"],
        check_last_items=True,
    ),
    EvalCase(
        name="uc1_mum_all_items",
        prompt="Show all items at STN-MUM",
        expected_tool="list_items",
        expected_codes=["ITM-301", "ITM-302", "ITM-303"],
        check_last_items=True,
    ),
    # --- Real-world casual & boundary queries captured from user testing ---
    EvalCase(
        name="out_of_stock_blr",
        prompt="Which items at STN-BLR are out of stock?",
        expected_tool="list_items",
        expected_codes=["ITM-103"],
        check_last_items=True,
    ),
    EvalCase(
        name="short_zero_qty",
        prompt="0 qty ?",
        expected_tool="list_items",
        expected_codes=["ITM-103"],
        check_last_items=True,
    ),
    EvalCase(
        name="all_stations_zero_qty",
        prompt="all station codes with qty 0",
        expected_tool="list_items",
        expected_codes=["ITM-103"],
        check_last_items=True,
    ),
    EvalCase(
        name="qty_less_than_5",
        prompt="what items have qty less than 5",
        expected_tool="list_items",
        expected_codes=["ITM-103", "ITM-302", "ITM-403"],
        check_last_items=True,
    ),
    EvalCase(
        name="qty_strict_less_than_4",
        prompt="Show items with qty less than 4",
        expected_tool="list_items",
        expected_codes=["ITM-103", "ITM-403"],
        check_last_items=True,
    ),
    EvalCase(
        name="short_more_than_5",
        prompt="more than 5 ?",
        expected_tool="list_items",
        expected_codes=[
            "ITM-101", "ITM-102", "ITM-201", "ITM-202", "ITM-203",
            "ITM-301", "ITM-303", "ITM-401", "ITM-402",
        ],
        check_last_items=True,
    ),
    EvalCase(
        name="casual_what_items_here",
        prompt="what items do we have here",
        expected_tool="list_items",
        expected_codes=ALL_12_CODES,
        check_last_items=True,
    ),
    EvalCase(
        name="all_items_now",
        prompt="what items do i have now",
        expected_tool="list_items",
        expected_codes=ALL_12_CODES,
        check_last_items=True,
    ),
    EvalCase(
        name="get_single_item",
        prompt="Check details for ITM-203",
        expected_tool="list_items",
        expected_codes=["ITM-203"],
        check_last_items=True,
    ),
    EvalCase(
        name="search_by_description",
        prompt="okay now how about stainless steel hex",
        expected_tool="list_items",
        expected_codes=["ITM-201"],
        check_last_items=True,
    ),
    EvalCase(
        name="search_code_by_desc",
        prompt="tell me what stainless steel hex item code is",
        expected_tool="list_items",
        expected_codes=["ITM-201"],
        check_last_items=True,
    ),
    EvalCase(
        name="desc_hydraulic_valve",
        prompt="find hydraulic valve",
        expected_tool="list_items",
        expected_codes=["ITM-101"],
        check_last_items=True,
    ),
    EvalCase(
        name="desc_cooling_fans_plural",
        prompt="do we have any cooling fans?",
        expected_tool="list_items",
        expected_codes=["ITM-202"],
        check_last_items=True,
    ),
    EvalCase(
        name="desc_where_usb_scanner",
        prompt="where is the usb scanner?",
        expected_tool="list_items",
        expected_codes=["ITM-102"],
        check_last_items=True,
    ),
    EvalCase(
        name="desc_steel_bolts",
        prompt="show me steel bolts",
        expected_tool="list_items",
        expected_codes=["ITM-201"],
        check_last_items=True,
    ),
    EvalCase(
        name="desc_check_battery_12v",
        prompt="check battery 12v",
        expected_tool="list_items",
        expected_codes=["ITM-401"],
        check_last_items=True,
    ),
    EvalCase(
        name="desc_emergency_button",
        prompt="emergency button",
        expected_tool="list_items",
        expected_codes=["ITM-403"],
        check_last_items=True,
    ),
    # --- Multi-turn rolling memory checks ---
    EvalCase(
        name="multiturn_blr_then_above12",
        setup_prompts=("Show all items at STN-BLR",),
        prompt="only above 12",
        expected_tool="list_items",
        expected_codes=["ITM-101"],
        check_last_items=True,
    ),
    EvalCase(
        name="multiturn_del_then_below10",
        setup_prompts=("Show all items at STN-DEL",),
        prompt="now less than 10",
        expected_tool="list_items",
        expected_codes=["ITM-202"],
        check_last_items=True,
    ),
    # --- Restraint checks (must NOT call tools) ---
    EvalCase(
        name="restraint_greeting",
        prompt="Hey, are you online? Reply in 4 words.",
        expected_tool=None,
    ),
    EvalCase(
        name="restraint_feedback",
        prompt="wait it looks in accurate",
        expected_tool=None,
    ),
    EvalCase(
        name="restraint_meta_query",
        prompt="yo what is this query?",
        expected_tool=None,
    ),
    EvalCase(
        name="restraint_good_after_list",
        setup_prompts=("what do we have here??",),
        prompt="good",
        expected_tool=None,
    ),
]


def run_eval(model_path: str | None = None) -> int:
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "eval_inventory.db"
        agent = InventoryAgent(model_path=model_path, db_path=db_path)
        print(
            f"Loaded {agent.service.model_path.name} "
            f"(KV warmup: {agent.warmup_ms:.0f} ms)"
        )
        print(f"Running {len(GOLDEN_CASES)} golden eval cases in fast 1-hop mode...\n")

        passed = 0
        latencies: list[float] = []
        failures: list[str] = []

        for case in GOLDEN_CASES:
            agent.reset_history()
            for setup_q in case.setup_prompts:
                agent.ask(setup_q, mode="tool", fast=True, use_history=True)

            res = agent.ask(
                case.prompt,
                mode="tool",
                fast=True,
                use_history=bool(case.setup_prompts),
            )
            latencies.append(res.latency_ms)

            actual_tool = res.tool_calls[0].name if res.tool_calls else None
            actual_args = res.tool_calls[0].arguments if res.tool_calls else {}
            actual_codes = [it.ItemCode for it in res.retrieved_items]
            last_codes = [it.ItemCode for it in agent.last_items]

            reasons: list[str] = []
            if actual_tool != case.expected_tool:
                reasons.append(f"tool={actual_tool!r} (expected {case.expected_tool!r})")
            if case.expected_tool is None and res.answer.startswith("0"):
                reasons.append(f"leaked leading '0' in reply: {res.answer!r}")
            if case.expected_codes is not None and actual_codes != case.expected_codes:
                reasons.append(f"codes={actual_codes} (expected {case.expected_codes})")
            if case.check_last_items and last_codes != case.expected_codes:
                reasons.append(f"last_items={last_codes} (expected {case.expected_codes})")

            if not reasons:
                passed += 1
                print(
                    f"[PASS] {case.name:<27} | {res.latency_ms:>6.0f} ms | "
                    f"tool={actual_tool} {actual_args}"
                )
            else:
                msg = (
                    f"[FAIL] {case.name:<27} | {res.latency_ms:>6.0f} ms | "
                    f"{'; '.join(reasons)} | args={actual_args}"
                )
                print(msg)
                failures.append(msg)

        latencies_sorted = sorted(latencies)
        avg_ms = sum(latencies) / len(latencies)
        p95_ms = latencies_sorted[min(len(latencies_sorted) - 1, int(len(latencies_sorted) * 0.95))]

        print("\n=== Eval Scorecard ===")
        print(f"Model : {agent.service.model_path.name}")
        print(f"Score : {passed}/{len(GOLDEN_CASES)} ({(passed / len(GOLDEN_CASES)) * 100:.1f}%)")
        print(f"Speed : avg {avg_ms:.0f} ms | p95 {p95_ms:.0f} ms")
        if failures:
            print("\nFailures:")
            for f in failures:
                print(f"  {f}")
            return 1
        return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run local LLM inventory eval harness.")
    parser.add_argument("--model", default=None, help="Path to GGUF model file to evaluate.")
    args = parser.parse_args()
    return run_eval(model_path=args.model)


if __name__ == "__main__":
    sys.exit(main())
