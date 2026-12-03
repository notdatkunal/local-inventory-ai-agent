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


def init_db(db_path: str | Path | None = None, seed: bool = True) -> Path:
    """Create the Item table if it does not exist and optionally seed sample rows."""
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
        if seed:
            count = conn.execute("SELECT COUNT(*) FROM Item").fetchone()[0]
            if count == 0:
                conn.executemany(
                    """
                    INSERT INTO Item (ItemCode, ItemDesc, qty, station_code)
                    VALUES (?, ?, ?, ?)
                    """,
                    SAMPLE_ITEMS,
                )
    return path


if __name__ == "__main__":
    db_file = init_db(seed=True)
    with get_connection(db_file) as conn:
        rows = conn.execute("SELECT ItemCode, ItemDesc, qty, station_code FROM Item ORDER BY ItemCode").fetchall()
    print(f"Initialized SQLite DB at {db_file} with {len(rows)} items:")
    for r in rows:
        print(f"  {r['ItemCode']} | {r['station_code']} | qty={r['qty']:>3} | {r['ItemDesc']}")
