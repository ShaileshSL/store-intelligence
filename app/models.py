"""
Event schema models — mirrors the required output schema exactly.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional
from uuid import UUID

from pydantic import BaseModel, Field, field_validator, model_validator


class EventType(str, Enum):
    ENTRY = "ENTRY"
    EXIT = "EXIT"
    ZONE_ENTER = "ZONE_ENTER"
    ZONE_EXIT = "ZONE_EXIT"
    ZONE_DWELL = "ZONE_DWELL"
    BILLING_QUEUE_JOIN = "BILLING_QUEUE_JOIN"
    BILLING_QUEUE_ABANDON = "BILLING_QUEUE_ABANDON"
    REENTRY = "REENTRY"


class Severity(str, Enum):
    INFO = "INFO"
    WARN = "WARN"
    CRITICAL = "CRITICAL"


class EventMetadata(BaseModel):
    queue_depth: Optional[int] = None
    sku_zone: Optional[str] = None
    session_seq: Optional[int] = None


class StoreEvent(BaseModel):
    event_id: UUID
    store_id: str = Field(..., min_length=1)
    camera_id: str = Field(..., min_length=1)
    visitor_id: str = Field(..., min_length=1)
    event_type: EventType
    timestamp: datetime
    zone_id: Optional[str] = None
    dwell_ms: int = Field(default=0, ge=0)
    is_staff: bool = False
    confidence: float = Field(..., ge=0.0, le=1.0)
    metadata: EventMetadata = Field(default_factory=EventMetadata)

    @model_validator(mode="after")
    def validate_zone_consistency(self) -> StoreEvent:
        zone_required = {EventType.ZONE_ENTER, EventType.ZONE_EXIT, EventType.ZONE_DWELL,
                         EventType.BILLING_QUEUE_JOIN, EventType.BILLING_QUEUE_ABANDON}
        if self.event_type in zone_required and not self.zone_id:
            raise ValueError(f"zone_id required for event_type={self.event_type}")
        return self

    @field_validator("timestamp")
    @classmethod
    def ensure_utc_aware(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            from datetime import timezone
            return v.replace(tzinfo=timezone.utc)
        return v


class EventBatch(BaseModel):
    events: list[StoreEvent] = Field(..., min_length=1, max_length=500)


class IngestResponse(BaseModel):
    accepted: int
    rejected: int
    duplicate: int
    errors: list[dict] = []


# ── API response models ────────────────────────────────────────────────────────

class ZoneDwellMetric(BaseModel):
    zone_id: str
    avg_dwell_ms: float
    visit_count: int


class StoreMetrics(BaseModel):
    store_id: str
    window_start: datetime
    window_end: datetime
    unique_visitors: int
    conversion_rate: float
    avg_dwell_per_zone: list[ZoneDwellMetric]
    queue_depth_now: int
    abandonment_rate: float


class FunnelStage(BaseModel):
    stage: str
    count: int
    drop_off_pct: float


class StoreFunnel(BaseModel):
    store_id: str
    stages: list[FunnelStage]
    total_sessions: int


class HeatmapZone(BaseModel):
    zone_id: str
    visit_frequency: int
    avg_dwell_ms: float
    normalised_score: float  # 0–100
    data_confidence: bool     # False if < 20 sessions


class StoreHeatmap(BaseModel):
    store_id: str
    zones: list[HeatmapZone]
    generated_at: datetime


class Anomaly(BaseModel):
    anomaly_id: str
    store_id: str
    anomaly_type: str
    severity: Severity
    detected_at: datetime
    description: str
    suggested_action: str
    metadata: Optional[dict] = None


class HealthStoreStatus(BaseModel):
    store_id: str
    last_event_ts: Optional[datetime]
    events_today: int
    status: str  # OK | STALE_FEED | NO_DATA


class HealthResponse(BaseModel):
    status: str
    uptime_seconds: float
    stores: list[HealthStoreStatus]
    db_ok: bool
    cache_ok: bool
