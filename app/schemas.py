from __future__ import annotations

from pydantic import BaseModel, Field


class ItemBase(BaseModel):
    ItemDesc: str = Field(..., min_length=1, description="Human-readable item description")
    qty: int = Field(..., ge=0, description="Available stock quantity")
    station_code: str = Field(..., min_length=1, description="Station identifier (e.g. STN-BLR)")


class ItemCreate(ItemBase):
    ItemCode: str = Field(..., min_length=1, description="Unique item code (e.g. ITM-101)")


class ItemUpdate(BaseModel):
    ItemDesc: str | None = Field(default=None, min_length=1)
    qty: int | None = Field(default=None, ge=0)
    station_code: str | None = Field(default=None, min_length=1)


class QtyAdjustRequest(BaseModel):
    delta: int = Field(..., description="Quantity change: positive to add stock, negative to deduct")


class Item(ItemBase):
    ItemCode: str


class StationSummary(BaseModel):
    station_code: str
    item_count: int
    total_qty: int
    out_of_stock_count: int


class ItemNotFoundError(Exception):
    pass


class ItemAlreadyExistsError(Exception):
    pass


class InsufficientStockError(Exception):
    pass
