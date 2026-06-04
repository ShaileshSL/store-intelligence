"""
emit.py — Event schema construction and emission.
Writes events to .jsonl and optionally POSTs to the API live.
"""
from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

BATCH_SIZE = 100   # How many events to buffer before flushing to API


def build_event(
    store_id: str,
    camera_id: str,
    visitor_id: str,
    event_type: str,
    timestamp: datetime,
    confidence: float,
    zone_id: Optional[str] = None,
    dwell_ms: int = 0,
    is_staff: bool = False,
    metadata: Optional[dict] = None,
) -> dict:
    """Construct a schema-compliant event dict."""
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)

    meta = {"queue_depth": None, "sku_zone": None, "session_seq": None}
    if metadata:
        meta.update(metadata)

    return {
        "event_id": str(uuid.uuid4()),
        "store_id": store_id,
        "camera_id": camera_id,
        "visitor_id": visitor_id,
        "event_type": event_type,
        "timestamp": timestamp.isoformat(),
        "zone_id": zone_id,
        "dwell_ms": dwell_ms,
        "is_staff": is_staff,
        "confidence": round(confidence, 4),
        "metadata": meta,
    }


class EventEmitter:
    """
    Buffers events and writes them to a .jsonl file.
    If api_url is set and live_mode=True, also flushes batches to the API.
    """

    def __init__(
        self,
        output_path: str = "events.jsonl",
        api_url: Optional[str] = None,
        live_mode: bool = False,
        batch_size: int = BATCH_SIZE,
    ):
        self.output_path = Path(output_path)
        self.api_url = api_url
        self.live_mode = live_mode
        self.batch_size = batch_size
        self._buffer: list[dict] = []
        self._file = open(self.output_path, "w")
        self._total_emitted = 0

    def emit(self, event: dict) -> None:
        self._file.write(json.dumps(event) + "\n")
        self._buffer.append(event)
        self._total_emitted += 1

        if self.live_mode and len(self._buffer) >= self.batch_size:
            self._flush_to_api()

    def flush(self) -> None:
        self._file.flush()
        if self.live_mode and self._buffer:
            self._flush_to_api()
        self._file.close()
        logger.info("Emitter closed. Total events: %d", self._total_emitted)

    def _flush_to_api(self) -> None:
        if not self.api_url:
            return
        batch = self._buffer[:]
        self._buffer.clear()
        try:
            resp = httpx.post(
                f"{self.api_url}/events/ingest",
                json={"events": batch},
                timeout=10.0,
            )
            resp.raise_for_status()
            result = resp.json()
            logger.info(
                "API ingest: accepted=%d rejected=%d duplicate=%d",
                result.get("accepted", 0),
                result.get("rejected", 0),
                result.get("duplicate", 0),
            )
        except Exception as exc:
            logger.error("API flush failed: %s — events buffered to disk only", exc)


def load_jsonl(path: str) -> list[dict]:
    """Load events from a .jsonl file for replay."""
    events = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def replay_to_api(jsonl_path: str, api_url: str, batch_size: int = 200) -> None:
    """Replay a saved .jsonl event file into the API (for testing / re-processing)."""
    events = load_jsonl(jsonl_path)
    logger.info("Replaying %d events from %s → %s", len(events), jsonl_path, api_url)

    for i in range(0, len(events), batch_size):
        batch = events[i: i + batch_size]
        try:
            resp = httpx.post(
                f"{api_url}/events/ingest",
                json={"events": batch},
                timeout=30.0,
            )
            resp.raise_for_status()
            r = resp.json()
            logger.info(
                "Batch %d–%d: accepted=%d rejected=%d duplicate=%d",
                i, i + len(batch), r["accepted"], r["rejected"], r["duplicate"],
            )
        except Exception as exc:
            logger.error("Replay batch %d failed: %s", i, exc)
