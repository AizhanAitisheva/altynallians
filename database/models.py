"""Pydantic data contracts shared between collectors, processing and analytics."""
from __future__ import annotations

from datetime import date, datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

DataStatus = Literal["live", "historical", "demo", "missing"]


class NewsItem(BaseModel):
    news_id: str
    title: str
    text: str = ""
    source_id: str
    url: str = ""
    published_at: date
    collected_at: datetime = Field(default_factory=datetime.now)
    language: str = "unknown"
    data_status: DataStatus = "demo"
    processing_status: Literal["raw", "processed", "error"] = "raw"

    @field_validator("title")
    @classmethod
    def _title_not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("title must not be empty")
        return v.strip()


class NewsSource(BaseModel):
    source_id: str
    name: str
    source_type: str
    reliability: float = Field(ge=0, le=1)
    url: str = ""
    connector: str = "none"  # rss / xml / api / manual / demo
    access_status: str = "not_checked"
    language: str = "ru"
    is_demo: bool = False


class IndicatorObservation(BaseModel):
    indicator_id: str
    obs_date: date
    value: Optional[float]
    unit: str
    source: str
    data_status: DataStatus = "demo"


class EventScore(BaseModel):
    """Result of the per-event formula I_i = P_i * D_i * sum(alpha_c * R_ic)."""

    direction: int = Field(ge=-1, le=1)
    direct_coefficient: float = Field(ge=0, le=1)
    risk_scores: dict[str, float]
    weighted_risk: float
    magnitude: float = Field(ge=0, le=5)
    impact: float = Field(ge=-5, le=5)
