"""
Store Intelligence API — FastAPI entrypoint.
Every request emits a structured log line with trace_id, store_id,
endpoint, latency_ms, event_count, status_code.
"""
from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

import redis.asyncio as aioredis
from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import db
import health as health_module
from anomalies import get_active_anomalies
from ingestion import ingest_batch
from metrics import get_store_funnel, get_store_heatmap, get_store_metrics
from models import EventBatch, IngestResponse

# ── Logging setup ──────────────────────────────────────────────────────────────

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format='{"time":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","message":%(message)s}',
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger("api")


# ── App lifecycle ──────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    await db.init_pool()
    redis_url = os.environ.get("REDIS_URL", "redis://localhost:6379")
    redis = aioredis.from_url(redis_url, decode_responses=True)
    health_module.set_redis(redis)
    yield
    await db.close_pool()
    await redis.aclose()


app = FastAPI(
    title="Store Intelligence API",
    version="1.0.0",
    description="Real-time retail analytics from CCTV event streams.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request logging middleware ─────────────────────────────────────────────────

@app.middleware("http")
async def log_requests(request: Request, call_next):
    trace_id = request.headers.get("X-Trace-Id", str(uuid.uuid4())[:8])
    store_id = request.path_params.get("store_id", "-")
    start = time.monotonic()

    request.state.trace_id = trace_id
    response = await call_next(request)

    latency_ms = round((time.monotonic() - start) * 1000, 1)
    logger.info(
        '"trace_id":"%s","store_id":"%s","endpoint":"%s %s","latency_ms":%s,"status_code":%s',
        trace_id,
        store_id,
        request.method,
        request.url.path,
        latency_ms,
        response.status_code,
    )
    response.headers["X-Trace-Id"] = trace_id
    return response


# ── Exception handlers — no raw stack traces in responses ─────────────────────

@app.exception_handler(Exception)
async def generic_handler(request: Request, exc: Exception):
    trace_id = getattr(request.state, "trace_id", "unknown")
    logger.error("Unhandled exception trace_id=%s: %s", trace_id, exc, exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"error": "internal_server_error", "trace_id": trace_id},
    )


@app.exception_handler(HTTPException)
async def http_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail, "trace_id": getattr(request.state, "trace_id", "unknown")},
    )


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.post("/events/ingest", response_model=IngestResponse, status_code=200)
async def ingest_events(batch: EventBatch, request: Request):
    """
    Accepts up to 500 events. Idempotent by event_id.
    Returns partial success: accepted/rejected/duplicate counts.
    """
    result = await ingest_batch(batch.events)
    # Log event_count per spec
    logger.info(
        '"trace_id":"%s","endpoint":"POST /events/ingest","event_count":%d',
        getattr(request.state, "trace_id", "-"),
        len(batch.events),
    )
    return result


@app.get("/stores/{store_id}/metrics")
async def store_metrics(store_id: str):
    """Today's live metrics: unique visitors, conversion rate, dwell, queue, abandonment."""
    try:
        return await get_store_metrics(store_id)
    except Exception as exc:
        logger.error("metrics error store=%s: %s", store_id, exc)
        _raise_db_error()


@app.get("/stores/{store_id}/funnel")
async def store_funnel(store_id: str):
    """Conversion funnel: Entry → Zone Visit → Billing Queue → Purchase."""
    try:
        return await get_store_funnel(store_id)
    except Exception as exc:
        logger.error("funnel error store=%s: %s", store_id, exc)
        _raise_db_error()


@app.get("/stores/{store_id}/heatmap")
async def store_heatmap(store_id: str):
    """Zone visit frequency + avg dwell, normalised 0-100."""
    try:
        return await get_store_heatmap(store_id)
    except Exception as exc:
        logger.error("heatmap error store=%s: %s", store_id, exc)
        _raise_db_error()


@app.get("/stores/{store_id}/anomalies")
async def store_anomalies(store_id: str):
    """Active operational anomalies with severity and suggested actions."""
    try:
        return await get_active_anomalies(store_id)
    except Exception as exc:
        logger.error("anomalies error store=%s: %s", store_id, exc)
        _raise_db_error()


@app.get("/health")
async def health_check():
    """Service status + per-store feed health. STALE_FEED if > 10 min lag."""
    try:
        return await health_module.get_health()
    except Exception as exc:
        logger.error("health check failed: %s", exc)
        return JSONResponse(
            status_code=503,
            content={"status": "degraded", "error": str(exc)},
        )


# ── Utility ────────────────────────────────────────────────────────────────────

def _raise_db_error():
    raise HTTPException(
        status_code=503,
        detail={
            "error": "service_unavailable",
            "message": "Upstream data store temporarily unavailable. Retry after a moment.",
        },
    )


# ── POS Transaction loader ─────────────────────────────────────────────────────

import csv
import io

@app.post("/pos/load")
async def load_pos_transactions(file: UploadFile = File(...)):
    """
    Load POS data into the database.
    Accepts two formats:
      1. Standard format: store_id, transaction_id, timestamp, basket_value_inr
      2. Purplle raw export: order_id, store_id, order_date, order_time, total_amount, ...

    Usage:
      curl -X POST http://localhost:8000/pos/load -F "file=@dataset/pos_transactions.csv"
      curl -X POST http://localhost:8000/pos/load -F "file=@dataset/Brigade_Bangalore_10_April_26.csv"
    """
    raw = await file.read()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    rows = list(reader)
    if not rows:
        return {"inserted": 0, "skipped": 0}

    # Detect format by column names
    first_keys = set(rows[0].keys())
    is_purplle_format = "order_id" in first_keys and "order_date" in first_keys

    inserted = skipped = 0

    # For Purplle format: aggregate line items to order level first
    if is_purplle_format:
        from collections import defaultdict
        order_map = defaultdict(lambda: {"store_id": None, "date": None, "time": None, "total": 0.0})
        for row in rows:
            oid = str(row["order_id"]).strip()
            order_map[oid]["store_id"] = row["store_id"].strip()
            order_map[oid]["date"]     = row["order_date"].strip()
            order_map[oid]["time"]     = row["order_time"].strip()
            try:
                order_map[oid]["total"] += float(str(row["total_amount"]).strip())
            except (ValueError, KeyError):
                pass
        records = [
            {
                "transaction_id": oid,
                "store_id": v["store_id"],
                "timestamp": _parse_purplle_ts(v["date"], v["time"]),
                "basket_value": round(v["total"], 2),
            }
            for oid, v in order_map.items()
        ]
    else:
        records = [
            {
                "transaction_id": row["transaction_id"].strip(),
                "store_id": row["store_id"].strip(),
                "timestamp": row["timestamp"].strip(),
                "basket_value": float(row["basket_value_inr"].strip()),
            }
            for row in rows
        ]

    async with db.acquire() as conn:
        async with conn.transaction():
            for rec in records:
                try:
                    await conn.execute(
                        """
                        INSERT INTO pos_transactions (transaction_id, store_id, timestamp, basket_value)
                        VALUES ($1, $2, $3, $4)
                        ON CONFLICT (transaction_id) DO NOTHING
                        """,
                        rec["transaction_id"],
                        rec["store_id"],
                        rec["timestamp"],
                        rec["basket_value"],
                    )
                    inserted += 1
                except Exception as e:
                    skipped += 1
                    logger.warning("Skipped POS record: %s — %s", rec, e)
    return {"inserted": inserted, "skipped": skipped, "format_detected": "purplle_raw" if is_purplle_format else "standard"}


def _parse_purplle_ts(date_str: str, time_str: str) -> str:
    """Convert DD-MM-YYYY + HH:MM:SS to ISO-8601 UTC string."""
    parts = date_str.split("-")
    if len(parts[0]) == 2:  # DD-MM-YYYY
        iso_date = f"{parts[2]}-{parts[1]}-{parts[0]}"
    else:  # already YYYY-MM-DD
        iso_date = date_str
    return f"{iso_date}T{time_str}Z"


@app.post("/pos/correlate/{store_id}")
async def correlate_pos(store_id: str):
    """Trigger POS-to-session correlation for a store after events are ingested."""
    from ingestion import correlate_pos_transactions
    async with db.acquire() as conn:
        matched = await correlate_pos_transactions(conn, store_id)
    return {"store_id": store_id, "newly_matched": matched}
