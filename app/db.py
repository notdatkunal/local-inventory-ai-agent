from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "inventory.db"

SAMPLE_ITEMS: list[tuple[str, str, int, str]] = [
    ("ITM-101", "Hydraulic Pressure Valve 12mm", 45, "STN-BLR"),
    ("ITM-102", "Optical Barcode Scanner USB", 12, "STN-BLR"),
    ("ITM-103", "Industrial Thermal Label Roll 4x6", 0, "STN-BLR"),
    ("ITM-201", "Stainless Steel Hex Bolt M8 Pack", 320, "STN-DEL"),
    ("ITM-202", "24V Brushless Cooling Fan", 6, "STN-DEL"),
    ("ITM-203", "PLC Relay Module 8-Channel", 18, "STN-DEL"),
    ("ITM-301", "Heavy Duty Conveyor Belt Roller", 25, "STN-MUM"),
    ("ITM-302", "Safety Light Curtain Sensor", 4, "STN-MUM"),
    ("ITM-303", "Pneumatic Air Filter Regulator", 52, "STN-MUM"),
    ("ITM-401", "Lithium Backup Battery Pack 12V", 15, "STN-HYD"),
    ("ITM-402", "Ethernet Patch Cable Cat6 5m", 140, "STN-HYD"),
    ("ITM-403", "Emergency Stop Push Button Switch", 3, "STN-HYD"),
]

SAMPLE_STATIONS: list[tuple[str, str, str, str, str]] = [
    ("STN-BLR", "Bengaluru Main Hub", "South", "Priya Nair", "priya.nair@inventory.local"),
    ("STN-DEL", "Delhi North Depot", "North", "Rohan Verma", "rohan.verma@inventory.local"),
    ("STN-MUM", "Mumbai West Hub", "West", "Aditi Shah", "aditi.shah@inventory.local"),
    ("STN-HYD", "Hyderabad Tech Center", "South", "Vikram Rao", "vikram.rao@inventory.local"),
]

SAMPLE_SUPPLIERS: list[tuple[str, str, int, str]] = [
    ("SUP-01", "Apex Fluid & Hydraulics", 5, "orders@apexhydraulics.local"),
    ("SUP-02", "VoltEdge Industrial Electronics", 7, "sales@voltedge.local"),
    ("SUP-03", "Indus Fasteners & Mechanicals", 3, "supply@indusfasteners.local"),
    ("SUP-04", "SafeGuard Plant Automation", 10, "support@safeguardauto.local"),
]

SAMPLE_ITEM_SUPPLIERS: list[tuple[str, str, float, int]] = [
    ("ITM-101", "SUP-01", 85.0, 15),
    ("ITM-102", "SUP-02", 120.0, 5),
    ("ITM-103", "SUP-03", 18.5, 20),
    ("ITM-201", "SUP-03", 12.0, 100),
    ("ITM-202", "SUP-02", 34.0, 10),
    ("ITM-203", "SUP-04", 210.0, 8),
    ("ITM-301", "SUP-03", 95.0, 10),
    ("ITM-302", "SUP-04", 460.0, 5),
    ("ITM-303", "SUP-01", 64.0, 15),
    ("ITM-401", "SUP-02", 145.0, 10),
    ("ITM-402", "SUP-02", 9.5, 50),
    ("ITM-403", "SUP-04", 42.0, 5),
]


def get_db_path(db_path: str | Path | None = None) -> Path:
    if db_path is not None:
        return Path(db_path)
    env_path = os.getenv("INVENTORY_DB_PATH")
    return Path(env_path) if env_path else DEFAULT_DB_PATH


@contextmanager
def get_connection(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    path = get_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


@contextmanager
def get_readonly_connection(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """Open SQLite strictly in read-only URI mode + PRAGMA query_only for guarded Text-to-SQL."""
    path = get_db_path(db_path).resolve()
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON")
    try:
        yield conn
    finally:
        conn.close()


def init_db(db_path: str | Path | None = None, seed: bool = True) -> Path:
    """Create the Item table, companion reporting tables/views, and seed sample rows."""
    path = get_db_path(db_path)
    with get_connection(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS Item (
                ItemCode TEXT PRIMARY KEY,
                ItemDesc TEXT NOT NULL,
                qty INTEGER NOT NULL CHECK (qty >= 0),
                station_code TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_item_station_code ON Item(station_code)"
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS Station (
                station_code TEXT PRIMARY KEY,
                station_name TEXT NOT NULL,
                region TEXT NOT NULL,
                manager_name TEXT NOT NULL,
                manager_email TEXT NOT NULL
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS Supplier (
                supplier_code TEXT PRIMARY KEY,
                supplier_name TEXT NOT NULL,
                lead_time_days INTEGER NOT NULL CHECK (lead_time_days >= 0),
                contact_email TEXT NOT NULL
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ItemSupplier (
                ItemCode TEXT PRIMARY KEY,
                supplier_code TEXT NOT NULL,
                unit_cost REAL NOT NULL CHECK (unit_cost >= 0),
                reorder_level INTEGER NOT NULL CHECK (reorder_level >= 0),
                FOREIGN KEY (ItemCode) REFERENCES Item(ItemCode),
                FOREIGN KEY (supplier_code) REFERENCES Supplier(supplier_code)
            )
            """
        )

        # Restricted table intentionally excluded from the Schema-RAG allowlist
        # to prove read-only guardrails reject unauthorized objects.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS InternalAuditLog (
                log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                actor TEXT NOT NULL,
                secret_note TEXT NOT NULL
            )
            """
        )

        conn.execute(
            """
            CREATE VIEW IF NOT EXISTS v_inventory_overview AS
            SELECT
                i.ItemCode,
                i.ItemDesc,
                i.qty,
                i.station_code,
                st.station_name,
                st.region,
                st.manager_name,
                st.manager_email,
                s.supplier_code,
                s.supplier_name,
                s.lead_time_days,
                isup.unit_cost,
                isup.reorder_level,
                ROUND(i.qty * isup.unit_cost, 2) AS stock_value
            FROM Item i
            LEFT JOIN Station st ON i.station_code = st.station_code
            LEFT JOIN ItemSupplier isup ON i.ItemCode = isup.ItemCode
            LEFT JOIN Supplier s ON isup.supplier_code = s.supplier_code
            """
        )

        if seed:
            if conn.execute("SELECT COUNT(*) FROM Item").fetchone()[0] == 0:
                conn.executemany(
                    "INSERT INTO Item (ItemCode, ItemDesc, qty, station_code) VALUES (?, ?, ?, ?)",
                    SAMPLE_ITEMS,
                )
            if conn.execute("SELECT COUNT(*) FROM Station").fetchone()[0] == 0:
                conn.executemany(
                    "INSERT INTO Station (station_code, station_name, region, manager_name, manager_email) VALUES (?, ?, ?, ?, ?)",
                    SAMPLE_STATIONS,
                )
            if conn.execute("SELECT COUNT(*) FROM Supplier").fetchone()[0] == 0:
                conn.executemany(
                    "INSERT INTO Supplier (supplier_code, supplier_name, lead_time_days, contact_email) VALUES (?, ?, ?, ?)",
                    SAMPLE_SUPPLIERS,
                )
            if conn.execute("SELECT COUNT(*) FROM ItemSupplier").fetchone()[0] == 0:
                conn.executemany(
                    "INSERT INTO ItemSupplier (ItemCode, supplier_code, unit_cost, reorder_level) VALUES (?, ?, ?, ?)",
                    SAMPLE_ITEM_SUPPLIERS,
                )
            if conn.execute("SELECT COUNT(*) FROM InternalAuditLog").fetchone()[0] == 0:
                conn.execute(
                    "INSERT INTO InternalAuditLog (actor, secret_note) VALUES (?, ?)",
                    ("system", "CONFIDENTIAL: must never be exposed to Text-to-SQL"),
                )
    return path


if __name__ == "__main__":
    db_file = init_db(seed=True)
    with get_connection(db_file) as conn:
        rows = conn.execute(
            "SELECT ItemCode, ItemDesc, qty, station_code, region, supplier_name, stock_value "
            "FROM v_inventory_overview ORDER BY ItemCode"
        ).fetchall()
    print(f"Initialized SQLite DB at {db_file} with {len(rows)} overview rows:")
    for r in rows:
        print(
            f"  {r['ItemCode']} | {r['station_code']} ({r['region']:<5}) | "
            f"qty={r['qty']:>3} | val=${r['stock_value']:>7.2f} | {r['ItemDesc']} [{r['supplier_name']}]"
        )
