"""
/health endpoint — service status, feed lag detection.
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

import redis.asyncio as aioredis

import db
from models import HealthResponse, HealthStoreStatus

_START_TIME = time.monotonic()
_redis: aioredis.Redis | None = None


def set_redis(r: aioredis.Redis) -> None:
    global _redis
    _redis = r


async def cache_ok() -> bool:
    try:
        return await _redis.ping() if _redis else False
    except Exception:
        return False


async def get_health() -> HealthResponse:
    db_healthy = await db.healthcheck()
    cache_healthy = await cache_ok()

    store_rows = await db.fetch(
        """
        SELECT fh.store_id,
               fh.last_event_ts,
               fh.events_today
        FROM feed_health fh
        ORDER BY fh.store_id
        """
    )

    now = datetime.now(timezone.utc)
    stale_threshold = now - timedelta(minutes=10)

    stores: list[HealthStoreStatus] = []
    for row in store_rows:
        last_ts = row["last_event_ts"]
        if last_ts is None:
            status = "NO_DATA"
        elif last_ts < stale_threshold:
            status = "STALE_FEED"
        else:
            status = "OK"

        stores.append(HealthStoreStatus(
            store_id=row["store_id"],
            last_event_ts=last_ts,
            events_today=row["events_today"],
            status=status,
        ))

    overall = "ok" if db_healthy and cache_healthy else "degraded"

    return HealthResponse(
        status=overall,
        uptime_seconds=round(time.monotonic() - _START_TIME, 1),
        stores=stores,
        db_ok=db_healthy,
        cache_ok=cache_healthy,
    )
