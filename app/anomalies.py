"""
Anomaly detection — runs on demand and returns active anomalies.

Anomaly types:
  BILLING_QUEUE_SPIKE   — current queue > 2× 7-day avg peak
  CONVERSION_DROP       — today's conversion < 70% of 7-day avg
  DEAD_ZONE             — named zone with 0 visits in last 30 min (during open hours)
  STALE_CAMERA_FEED     — no events from a camera in last 10 min
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

from db import fetch, fetchrow, fetchval
from models import Anomaly, Severity

logger = logging.getLogger(__name__)


async def get_active_anomalies(store_id: str) -> list[Anomaly]:
    anomalies: list[Anomaly] = []
    now = datetime.now(timezone.utc)

    anomalies.extend(await _check_queue_spike(store_id, now))
    anomalies.extend(await _check_conversion_drop(store_id, now))
    anomalies.extend(await _check_dead_zones(store_id, now))
    anomalies.extend(await _check_stale_feeds(store_id, now))

    return anomalies


# ── Individual detectors ───────────────────────────────────────────────────────

async def _check_queue_spike(store_id: str, now: datetime) -> list[Anomaly]:
    """BILLING_QUEUE_SPIKE — current queue depth vs 7-day historical peak avg."""
    current_q = await fetchval(
        """
        SELECT queue_depth FROM events
        WHERE store_id=$1 AND event_type='BILLING_QUEUE_JOIN'
        ORDER BY timestamp DESC LIMIT 1
        """,
        store_id,
    )
    if not current_q:
        return []

    # 7-day avg peak (max queue per day, averaged)
    hist_avg = await fetchval(
        """
        SELECT AVG(daily_max) FROM (
            SELECT DATE(timestamp) AS day, MAX(queue_depth) AS daily_max
            FROM events
            WHERE store_id=$1
              AND event_type='BILLING_QUEUE_JOIN'
              AND timestamp >= NOW() - INTERVAL '7 days'
            GROUP BY DATE(timestamp)
        ) sub
        """,
        store_id,
    )

    threshold = (hist_avg or 0) * 2
    if current_q > max(threshold, 5):  # Always alert if >5 even without history
        return [Anomaly(
            anomaly_id=f"QS_{store_id}_{now.strftime('%Y%m%d%H%M')}",
            store_id=store_id,
            anomaly_type="BILLING_QUEUE_SPIKE",
            severity=Severity.CRITICAL if current_q > threshold * 1.5 else Severity.WARN,
            detected_at=now,
            description=f"Billing queue depth {current_q} exceeds 2× 7-day average ({f'{hist_avg:.1f}' if hist_avg is not None else 'N/A'})",
            suggested_action="Deploy additional cashier or open express checkout lane.",
            metadata={"current_queue": current_q, "historical_avg": hist_avg},
        )]
    return []


async def _check_conversion_drop(store_id: str, now: datetime) -> list[Anomaly]:
    """CONVERSION_DROP — today's rate < 70% of 7-day avg."""
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)

    today_total = await fetchval(
        "SELECT COUNT(*) FROM visitor_sessions WHERE store_id=$1 AND is_staff=FALSE AND entry_time >= $2",
        store_id, today_start,
    ) or 0
    today_converted = await fetchval(
        "SELECT COUNT(*) FROM visitor_sessions WHERE store_id=$1 AND is_staff=FALSE AND converted=TRUE AND entry_time >= $2",
        store_id, today_start,
    ) or 0

    if today_total < 10:
        return []  # Insufficient data

    today_rate = today_converted / today_total

    # 7-day avg (excluding today)
    hist_rate = await fetchval(
        """
        SELECT AVG(daily_rate) FROM (
            SELECT DATE(entry_time) AS day,
                   SUM(converted::int)::float / NULLIF(COUNT(*), 0) AS daily_rate
            FROM visitor_sessions
            WHERE store_id=$1 AND is_staff=FALSE
              AND entry_time >= NOW() - INTERVAL '8 days'
              AND entry_time < $2
            GROUP BY DATE(entry_time)
            HAVING COUNT(*) >= 5
        ) sub
        """,
        store_id,
        today_start,
    )

    if hist_rate and today_rate < hist_rate * 0.7:
        return [Anomaly(
            anomaly_id=f"CD_{store_id}_{now.strftime('%Y%m%d%H%M')}",
            store_id=store_id,
            anomaly_type="CONVERSION_DROP",
            severity=Severity.WARN,
            detected_at=now,
            description=(
                f"Today's conversion rate {today_rate:.1%} is "
                f"{((hist_rate - today_rate)/hist_rate)*100:.0f}% below 7-day avg {hist_rate:.1%}"
            ),
            suggested_action="Review pricing, promotions, and staff engagement on floor. Check for product out-of-stock.",
            metadata={"today_rate": today_rate, "hist_rate": hist_rate},
        )]
    return []


async def _check_dead_zones(store_id: str, now: datetime) -> list[Anomaly]:
    """DEAD_ZONE — any zone with 0 visits in last 30 min while store has traffic."""
    cutoff = now - timedelta(minutes=30)

    # Only flag if store has had at least some foot traffic recently
    recent_entries = await fetchval(
        "SELECT COUNT(*) FROM events WHERE store_id=$1 AND event_type='ENTRY' AND timestamp >= $2",
        store_id, cutoff,
    ) or 0
    if recent_entries < 3:
        return []

    # Zones active in the last 7 days but silent in last 30 min
    dead_zones = await fetch(
        """
        SELECT DISTINCT zone_id FROM events
        WHERE store_id=$1 AND zone_id IS NOT NULL
          AND timestamp >= NOW() - INTERVAL '7 days'
          AND zone_id NOT IN (
              SELECT DISTINCT zone_id FROM events
              WHERE store_id=$1 AND zone_id IS NOT NULL AND timestamp >= $2
          )
        """,
        store_id,
        cutoff,
    )

    return [
        Anomaly(
            anomaly_id=f"DZ_{store_id}_{r['zone_id']}_{now.strftime('%Y%m%d%H%M')}",
            store_id=store_id,
            anomaly_type="DEAD_ZONE",
            severity=Severity.INFO,
            detected_at=now,
            description=f"Zone {r['zone_id']} has had 0 customer visits in the last 30 minutes despite store activity.",
            suggested_action=f"Check zone {r['zone_id']} for display issues or restocking needs.",
            metadata={"zone_id": r["zone_id"]},
        )
        for r in dead_zones
    ]


async def _check_stale_feeds(store_id: str, now: datetime) -> list[Anomaly]:
    """STALE_CAMERA_FEED — camera with no events in > 10 min."""
    cutoff = now - timedelta(minutes=10)
    stale = await fetch(
        """
        SELECT camera_id, MAX(timestamp) AS last_seen
        FROM events
        WHERE store_id=$1
          AND timestamp >= NOW() - INTERVAL '1 day'
        GROUP BY camera_id
        HAVING MAX(timestamp) < $2
        """,
        store_id,
        cutoff,
    )

    return [
        Anomaly(
            anomaly_id=f"SF_{store_id}_{r['camera_id']}_{now.strftime('%Y%m%d%H%M')}",
            store_id=store_id,
            anomaly_type="STALE_CAMERA_FEED",
            severity=Severity.CRITICAL,
            detected_at=now,
            description=f"Camera {r['camera_id']} last sent events at {r['last_seen'].isoformat()}.",
            suggested_action=f"Check network connectivity and power for camera {r['camera_id']}. Review DVR logs.",
            metadata={"camera_id": r["camera_id"], "last_seen": r["last_seen"].isoformat()},
        )
        for r in stale
    ]
