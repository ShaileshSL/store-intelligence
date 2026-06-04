"""
Real-time metric computation for /stores/{id}/metrics and /stores/{id}/funnel.
All queries exclude is_staff=TRUE sessions.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone

from db import fetch, fetchrow, fetchval
from models import (
    FunnelStage,
    HeatmapZone,
    StoreFunnel,
    StoreHeatmap,
    StoreMetrics,
    ZoneDwellMetric,
)

logger = logging.getLogger(__name__)

_TODAY_START = "date_trunc('day', NOW() AT TIME ZONE 'UTC')"


async def get_store_metrics(store_id: str) -> StoreMetrics:
    """Today's live metrics for a single store."""

    # Unique customer visitors today (exclude staff, deduplicate re-entries)
    unique_visitors = await fetchval(
        f"""
        SELECT COUNT(DISTINCT visitor_id)
        FROM visitor_sessions
        WHERE store_id = $1
          AND is_staff = FALSE
          AND entry_time >= {_TODAY_START}
        """,
        store_id,
    ) or 0

    # Conversion rate = converted sessions / total sessions
    total_sessions = await fetchval(
        f"""
        SELECT COUNT(*) FROM visitor_sessions
        WHERE store_id=$1 AND is_staff=FALSE AND entry_time >= {_TODAY_START}
        """,
        store_id,
    ) or 0

    converted_sessions = await fetchval(
        f"""
        SELECT COUNT(*) FROM visitor_sessions
        WHERE store_id=$1 AND is_staff=FALSE AND converted=TRUE
          AND entry_time >= {_TODAY_START}
        """,
        store_id,
    ) or 0

    conversion_rate = (converted_sessions / total_sessions) if total_sessions > 0 else 0.0

    # Avg dwell per zone
    zone_rows = await fetch(
        f"""
        SELECT zone_id,
               AVG(dwell_ms)::float  AS avg_dwell,
               COUNT(*)              AS visit_count
        FROM events
        WHERE store_id=$1
          AND event_type IN ('ZONE_DWELL','ZONE_ENTER')
          AND is_staff=FALSE
          AND zone_id IS NOT NULL
          AND timestamp >= {_TODAY_START}
        GROUP BY zone_id
        ORDER BY avg_dwell DESC
        """,
        store_id,
    )
    zone_metrics = [
        ZoneDwellMetric(
            zone_id=r["zone_id"],
            avg_dwell_ms=r["avg_dwell"],
            visit_count=r["visit_count"],
        )
        for r in zone_rows
    ]

    # Current queue depth (most recent BILLING_QUEUE_JOIN event)
    queue_row = await fetchrow(
        """
        SELECT queue_depth FROM events
        WHERE store_id=$1 AND event_type='BILLING_QUEUE_JOIN'
        ORDER BY timestamp DESC LIMIT 1
        """,
        store_id,
    )
    queue_depth_now = queue_row["queue_depth"] if queue_row and queue_row["queue_depth"] else 0

    # Abandonment rate = BILLING_QUEUE_ABANDON / BILLING_QUEUE_JOIN today
    billing_joins = await fetchval(
        f"""
        SELECT COUNT(*) FROM events
        WHERE store_id=$1 AND event_type='BILLING_QUEUE_JOIN'
          AND is_staff=FALSE AND timestamp >= {_TODAY_START}
        """,
        store_id,
    ) or 0

    billing_abandons = await fetchval(
        f"""
        SELECT COUNT(*) FROM events
        WHERE store_id=$1 AND event_type='BILLING_QUEUE_ABANDON'
          AND is_staff=FALSE AND timestamp >= {_TODAY_START}
        """,
        store_id,
    ) or 0

    abandonment_rate = (billing_abandons / billing_joins) if billing_joins > 0 else 0.0

    now = datetime.now(timezone.utc)
    day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)

    return StoreMetrics(
        store_id=store_id,
        window_start=day_start,
        window_end=now,
        unique_visitors=unique_visitors,
        conversion_rate=round(conversion_rate, 4),
        avg_dwell_per_zone=zone_metrics,
        queue_depth_now=queue_depth_now,
        abandonment_rate=round(abandonment_rate, 4),
    )


async def get_store_funnel(store_id: str) -> StoreFunnel:
    """
    Conversion funnel: Entry → Zone Visit → Billing Queue → Purchase
    Session is the unit; re-entries do NOT create new sessions.
    """
    total = await fetchval(
        f"""
        SELECT COUNT(DISTINCT visitor_id) FROM visitor_sessions
        WHERE store_id=$1 AND is_staff=FALSE AND entry_time >= {_TODAY_START}
        """,
        store_id,
    ) or 0

    zone_visited = await fetchval(
        f"""
        SELECT COUNT(DISTINCT visitor_id) FROM visitor_sessions
        WHERE store_id=$1 AND is_staff=FALSE
          AND array_length(zones_visited, 1) > 0
          AND entry_time >= {_TODAY_START}
        """,
        store_id,
    ) or 0

    reached_billing = await fetchval(
        f"""
        SELECT COUNT(DISTINCT visitor_id) FROM visitor_sessions
        WHERE store_id=$1 AND is_staff=FALSE AND reached_billing=TRUE
          AND entry_time >= {_TODAY_START}
        """,
        store_id,
    ) or 0

    purchased = await fetchval(
        f"""
        SELECT COUNT(DISTINCT visitor_id) FROM visitor_sessions
        WHERE store_id=$1 AND is_staff=FALSE AND converted=TRUE
          AND entry_time >= {_TODAY_START}
        """,
        store_id,
    ) or 0

    def drop_pct(current: int, previous: int) -> float:
        if previous == 0:
            return 0.0
        return round((1 - current / previous) * 100, 1)

    stages = [
        FunnelStage(stage="Entry", count=total, drop_off_pct=0.0),
        FunnelStage(stage="Zone Visit", count=zone_visited, drop_off_pct=drop_pct(zone_visited, total)),
        FunnelStage(stage="Billing Queue", count=reached_billing, drop_off_pct=drop_pct(reached_billing, zone_visited)),
        FunnelStage(stage="Purchase", count=purchased, drop_off_pct=drop_pct(purchased, reached_billing)),
    ]

    return StoreFunnel(store_id=store_id, stages=stages, total_sessions=total)


async def get_store_heatmap(store_id: str) -> StoreHeatmap:
    """Zone visit frequency + avg dwell, normalised 0-100."""
    rows = await fetch(
        f"""
        SELECT zone_id,
               COUNT(*)        AS visit_count,
               AVG(dwell_ms)   AS avg_dwell
        FROM events
        WHERE store_id=$1
          AND is_staff=FALSE
          AND zone_id IS NOT NULL
          AND event_type IN ('ZONE_ENTER','ZONE_DWELL')
          AND timestamp >= {_TODAY_START}
        GROUP BY zone_id
        """,
        store_id,
    )

    if not rows:
        return StoreHeatmap(
            store_id=store_id,
            zones=[],
            generated_at=datetime.now(timezone.utc),
        )

    max_visits = max(r["visit_count"] for r in rows) or 1
    total_sessions = await fetchval(
        f"""
        SELECT COUNT(*) FROM visitor_sessions
        WHERE store_id=$1 AND is_staff=FALSE AND entry_time >= {_TODAY_START}
        """,
        store_id,
    ) or 0
    low_confidence = total_sessions < 20

    zones = [
        HeatmapZone(
            zone_id=r["zone_id"],
            visit_frequency=r["visit_count"],
            avg_dwell_ms=float(r["avg_dwell"]) if r["avg_dwell"] else 0.0,
            normalised_score=round((r["visit_count"] / max_visits) * 100, 1),
            data_confidence=not low_confidence,
        )
        for r in rows
    ]

    return StoreHeatmap(
        store_id=store_id,
        zones=zones,
        generated_at=datetime.now(timezone.utc),
    )
