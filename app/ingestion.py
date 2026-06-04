"""
Ingestion layer — validates, deduplicates, stores events, updates sessions.
Idempotent by event_id: safe to replay the same batch.
"""
from __future__ import annotations

import logging
from datetime import timezone
from uuid import UUID

import asyncpg

from db import acquire
from models import EventType, IngestResponse, StoreEvent

logger = logging.getLogger(__name__)

# ── Public entry point ─────────────────────────────────────────────────────────


async def ingest_batch(events: list[StoreEvent]) -> IngestResponse:
    accepted = rejected = duplicate = 0
    errors: list[dict] = []

    async with acquire() as conn:
        async with conn.transaction():
            for ev in events:
                try:
                    result = await _insert_event(conn, ev)
                    if result == "dup":
                        duplicate += 1
                    else:
                        accepted += 1
                        await _upsert_session(conn, ev)
                        await _update_feed_health(conn, ev)
                except Exception as exc:
                    rejected += 1
                    errors.append({"event_id": str(ev.event_id), "error": str(exc)})
                    logger.warning("Rejected event %s: %s", ev.event_id, exc)

    return IngestResponse(
        accepted=accepted,
        rejected=rejected,
        duplicate=duplicate,
        errors=errors,
    )


# ── Private helpers ────────────────────────────────────────────────────────────


async def _insert_event(conn: asyncpg.Connection, ev: StoreEvent) -> str:
    """Insert event, return 'dup' if already present (idempotent)."""
    existing = await conn.fetchval(
        "SELECT 1 FROM events WHERE event_id = $1", ev.event_id
    )
    if existing:
        return "dup"

    await conn.execute(
        """
        INSERT INTO events (
            event_id, store_id, camera_id, visitor_id, event_type,
            timestamp, zone_id, dwell_ms, is_staff, confidence,
            queue_depth, sku_zone, session_seq
        ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13)
        """,
        ev.event_id,
        ev.store_id,
        ev.camera_id,
        ev.visitor_id,
        ev.event_type.value,
        ev.timestamp,
        ev.zone_id,
        ev.dwell_ms,
        ev.is_staff,
        ev.confidence,
        ev.metadata.queue_depth,
        ev.metadata.sku_zone,
        ev.metadata.session_seq,
    )
    return "ok"


async def _upsert_session(conn: asyncpg.Connection, ev: StoreEvent) -> None:
    """Keep visitor_sessions materialised view up to date."""
    session_id = _session_key(ev.visitor_id, ev.timestamp)

    existing = await conn.fetchrow(
        "SELECT * FROM visitor_sessions WHERE session_id = $1", session_id
    )

    if existing is None:
        await conn.execute(
            """
            INSERT INTO visitor_sessions
                (session_id, store_id, visitor_id, is_staff,
                 entry_time, zones_visited, reached_billing)
            VALUES ($1, $2, $3, $4, $5, $6, $7)
            ON CONFLICT (session_id) DO NOTHING
            """,
            session_id,
            ev.store_id,
            ev.visitor_id,
            ev.is_staff,
            ev.timestamp if ev.event_type == EventType.ENTRY else None,
            [],
            False,
        )

    if ev.event_type == EventType.EXIT:
        await conn.execute(
            "UPDATE visitor_sessions SET exit_time=$1, last_updated=NOW() WHERE session_id=$2",
            ev.timestamp,
            session_id,
        )

    if ev.event_type in (EventType.ZONE_ENTER, EventType.ZONE_DWELL) and ev.zone_id:
        await conn.execute(
            """
            UPDATE visitor_sessions
            SET zones_visited = CASE
                    WHEN $2 = ANY(zones_visited) THEN zones_visited
                    ELSE array_append(zones_visited, $2)
                END,
                reached_billing = reached_billing OR ($2 = 'BILLING'),
                last_updated = NOW()
            WHERE session_id = $1
            """,
            session_id,
            ev.zone_id,
        )

    if ev.event_type == EventType.REENTRY:
        await conn.execute(
            """
            UPDATE visitor_sessions
            SET reentry_count = reentry_count + 1, last_updated = NOW()
            WHERE session_id = $1
            """,
            session_id,
        )


async def _update_feed_health(conn: asyncpg.Connection, ev: StoreEvent) -> None:
    await conn.execute(
        """
        INSERT INTO feed_health (store_id, last_event_ts, events_today, last_updated)
        VALUES ($1, $2, 1, NOW())
        ON CONFLICT (store_id) DO UPDATE
        SET last_event_ts = GREATEST(feed_health.last_event_ts, $2),
            events_today  = feed_health.events_today + 1,
            last_updated  = NOW()
        """,
        ev.store_id,
        ev.timestamp,
    )


def _session_key(visitor_id: str, ts) -> str:
    """One session per visitor per calendar day (UTC)."""
    day = ts.astimezone(timezone.utc).strftime("%Y%m%d")
    return f"{visitor_id}_{day}"


# ── POS correlation ────────────────────────────────────────────────────────────


async def correlate_pos_transactions(
    conn: asyncpg.Connection, store_id: str
) -> int:
    """
    Match POS transactions to visitor sessions.
    Rule: visitor in billing zone within 5 minutes before txn timestamp.
    Returns number of new matches made.
    """
    rows = await conn.fetch(
        """
        SELECT t.transaction_id, t.timestamp AS txn_ts, t.store_id
        FROM pos_transactions t
        WHERE t.store_id = $1 AND t.matched_session IS NULL
        ORDER BY t.timestamp
        """,
        store_id,
    )

    matched = 0
    for row in rows:
        # Find a session that was in billing zone just before transaction
        session = await conn.fetchrow(
            """
            SELECT vs.session_id
            FROM visitor_sessions vs
            WHERE vs.store_id = $1
              AND vs.reached_billing = TRUE
              AND vs.is_staff = FALSE
              AND vs.entry_time <= $2
              AND (vs.exit_time IS NULL OR vs.exit_time >= $2 - INTERVAL '5 minutes')
              AND vs.converted = FALSE
            ORDER BY ABS(EXTRACT(EPOCH FROM (vs.exit_time - $2)))
            LIMIT 1
            """,
            store_id,
            row["txn_ts"],
        )
        if session:
            await conn.execute(
                """
                UPDATE visitor_sessions
                SET converted = TRUE, conversion_txn = $1, last_updated = NOW()
                WHERE session_id = $2
                """,
                row["transaction_id"],
                session["session_id"],
            )
            await conn.execute(
                "UPDATE pos_transactions SET matched_session=$1 WHERE transaction_id=$2",
                session["session_id"],
                row["transaction_id"],
            )
            matched += 1

    return matched
