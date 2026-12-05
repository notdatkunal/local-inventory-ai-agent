from __future__ import annotations

import os
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from app.agent import retrieve_rag_context
from app.api import app
from app.db import init_db
from app.services import item_service, sql_rag_service


def run_tests() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_db = Path(tmpdir) / "test_inventory.db"
        os.environ["INVENTORY_DB_PATH"] = str(tmp_db)
        init_db(tmp_db, seed=True)

        with TestClient(app) as client:
            # Health check
            r = client.get("/health")
            assert r.status_code == 200 and r.json() == {"status": "ok"}

            # List seeded items
            r = client.get("/items")
            assert r.status_code == 200
            items = r.json()
            assert len(items) == 12, f"Expected 12 seeded items, got {len(items)}"

            # Filter by station_code & low stock (<= 12) vs strict less than (< 12)
            r = client.get("/items", params={"station_code": "STN-BLR", "max_qty": 12})
            assert r.status_code == 200
            codes = [it["ItemCode"] for it in r.json()]
            assert codes == ["ITM-102", "ITM-103"], codes

            r = client.get(
                "/items",
                params={"station_code": "STN-BLR", "max_qty": 12, "max_qty_exclusive": True},
            )
            assert r.status_code == 200
            assert [it["ItemCode"] for it in r.json()] == ["ITM-103"]

            # Filter by station_code & qty strictly above (> 12) vs at least (>= 12)
            r = client.get(
                "/items",
                params={"station_code": "STN-BLR", "min_qty": 12, "min_qty_exclusive": True},
            )
            assert r.status_code == 200
            assert [it["ItemCode"] for it in r.json()] == ["ITM-101"]

            r = client.get(
                "/items",
                params={"station_code": "STN-BLR", "min_qty": 12, "min_qty_exclusive": False},
            )
            assert r.status_code == 200
            assert [it["ItemCode"] for it in r.json()] == ["ITM-101", "ITM-102"]

            # Search by description keyword (single, multi-token non-contiguous, reordered, and plural)
            r = client.get("/items", params={"query": "valve"})
            assert r.status_code == 200
            assert len(r.json()) == 1 and r.json()[0]["ItemCode"] == "ITM-101"

            for q_text, expected_code in [
                ("hydraulic valve", "ITM-101"),
                ("steel bolts", "ITM-201"),
                ("usb scanner", "ITM-102"),
                ("battery 12v", "ITM-401"),
                ("emergency button", "ITM-403"),
                ("cooling fans", "ITM-202"),
            ]:
                r = client.get("/items", params={"query": q_text})
                assert r.status_code == 200
                got = [it["ItemCode"] for it in r.json()]
                assert got == [expected_code], f"query={q_text!r} got {got}"

            # Create new item
            r = client.post(
                "/items",
                json={
                    "ItemCode": "ITM-999",
                    "ItemDesc": "Test Servo Motor 48V",
                    "qty": 10,
                    "station_code": "STN-BLR",
                },
            )
            assert r.status_code == 201, r.text
            assert r.json()["qty"] == 10

            # Duplicate create returns 409
            r = client.post(
                "/items",
                json={
                    "ItemCode": "ITM-999",
                    "ItemDesc": "Duplicate",
                    "qty": 1,
                    "station_code": "STN-BLR",
                },
            )
            assert r.status_code == 409

            # Adjust stock quantity (+5, then -3, then invalid -100)
            r = client.patch("/items/ITM-999/qty", json={"delta": 5})
            assert r.status_code == 200 and r.json()["qty"] == 15

            r = client.patch("/items/ITM-999/qty", json={"delta": -3})
            assert r.status_code == 200 and r.json()["qty"] == 12

            r = client.patch("/items/ITM-999/qty", json={"delta": -100})
            assert r.status_code == 400

            # Update item fields
            r = client.put("/items/ITM-999", json={"station_code": "STN-DEL"})
            assert r.status_code == 200 and r.json()["station_code"] == "STN-DEL"

            # Verify direct service reuse returns identical state
            direct_item = item_service.get_item("ITM-999")
            assert direct_item.qty == 12 and direct_item.station_code == "STN-DEL"

            # Station summary
            r = client.get("/stations/summary", params={"station_code": "STN-BLR"})
            assert r.status_code == 200
            summary = r.json()[0]
            assert summary["item_count"] == 3 and summary["out_of_stock_count"] == 1

            # Verify RAG retriever uses shared item_service without duplicating SQL
            rag_items, rag_ctx = retrieve_rag_context("Which items at STN-BLR are out of stock?")
            rag_codes = [it.ItemCode for it in rag_items]
            assert "ITM-103" in rag_codes and "STN-BLR" in rag_ctx

            # Verify hybrid semantic search via local BGE embeddings
            for sem_q, expected_code in [
                ("fasteners for mounting", "ITM-201"),
                ("machine shutoff switch", "ITM-403"),
                ("something to cool a cabinet", "ITM-202"),
            ]:
                r = client.get("/items/semantic-search", params={"query": sem_q, "top_k": 3})
                assert r.status_code == 200, r.text
                hits = r.json()
                top2_codes = [h["item"]["ItemCode"] for h in hits[:2]]
                assert expected_code in top2_codes, (
                    f"semantic query={sem_q!r} top2={hits[:2]}"
                )

            # Verify Schema-RAG retrieves relevant DDL cards
            sup_cards = [c.name for c, _ in sql_rag_service.retrieve_schema_cards("supplier lead time days", top_k=3)]
            assert "Supplier" in sup_cards or "v_inventory_overview" in sup_cards, sup_cards

            # Verify guarded read-only SQL execution & T-SQL TOP transpilation
            r = client.post(
                "/sql/query",
                json={
                    "sql": "SELECT ItemCode, region, supplier_name FROM v_inventory_overview WHERE region = 'South' ORDER BY ItemCode"
                },
            )
            assert r.status_code == 200, r.text
            south_codes = [row["ItemCode"] for row in r.json()["rows"]]
            assert south_codes == ["ITM-101", "ITM-102", "ITM-103", "ITM-401", "ITM-402", "ITM-403"], south_codes
            assert "LIMIT 100" in r.json()["sql"].upper()

            r = client.post("/sql/query", json={"sql": "SELECT TOP 3 ItemCode FROM Item ORDER BY qty DESC"})
            assert r.status_code == 200, r.text
            assert len(r.json()["rows"]) == 3 and "LIMIT 3" in r.json()["sql"].upper()

            # Verify sqlglot guard blocks writes, stacked queries, and unauthorized tables
            for blocked_sql in [
                "DROP TABLE Item",
                "DELETE FROM Item WHERE ItemCode = 'ITM-101'",
                "UPDATE Item SET qty = 0",
                "INSERT INTO Item VALUES ('X', 'X', 1, 'STN-BLR')",
                "PRAGMA table_info(Item)",
                "SELECT * FROM Item; DROP TABLE Item",
                "SELECT * FROM InternalAuditLog",
                "SELECT * FROM sqlite_master",
                "SELECT * FROM Item WHERE EXISTS (SELECT 1 FROM InternalAuditLog)",
            ]:
                r = client.post("/sql/query", json={"sql": blocked_sql})
                assert r.status_code == 403, f"Expected 403 for {blocked_sql!r}, got {r.status_code}"

            # Delete item & confirm 404 after delete
            r = client.delete("/items/ITM-999")
            assert r.status_code == 200 and r.json() == {"deleted": "ITM-999"}
            assert client.get("/items/ITM-999").status_code == 404

    print("All API + shared service-layer tests passed!")


if __name__ == "__main__":
    run_tests()
