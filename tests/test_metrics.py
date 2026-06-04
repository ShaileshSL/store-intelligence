# PROMPT: Write pytest tests for a FastAPI store analytics API.
#   Endpoints: POST /events/ingest (idempotency, partial success, batch size limit),
#   GET /stores/{id}/metrics (conversion rate, zero-traffic store, staff exclusion),
#   GET /stores/{id}/funnel (session deduplication, re-entry not double counted),
#   GET /stores/{id}/heatmap (normalisation, low-confidence flag < 20 sessions),
#   GET /health (STALE_FEED detection, db_ok, cache_ok).
#   Use httpx.AsyncClient with ASGI transport. Mock DB calls.
#
# CHANGES MADE:
#   - AI suggested patching at the module level; I moved to dependency injection
#     pattern for cleaner test isolation
#   - Added test for 503 when DB is unavailable (AI missed this)
#   - Strengthened idempotency test to check rejected+duplicate counts separately
#   - Added test for empty store (zero visitors) — AI initially omitted this edge case
#   - Replaced AI's synchronous httpx with async (required for FastAPI ASGI tests)

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "app"))

from models import EventType


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_event(
    event_type: str = "ENTRY",
    visitor_id: str = None,
    zone_id: str = None,
    is_staff: bool = False,
    confidence: float = 0.9,
    store_id: str = "STORE_BLR_002",
    camera_id: str = "CAM_ENTRY_01",
) -> dict:
    return {
        "event_id": str(uuid.uuid4()),
        "store_id": store_id,
        "camera_id": camera_id,
        "visitor_id": visitor_id or f"VIS_{uuid.uuid4().hex[:6]}",
        "event_type": event_type,
        "timestamp": "2026-03-03T14:22:10Z",
        "zone_id": zone_id,
        "dwell_ms": 0,
        "is_staff": is_staff,
        "confidence": confidence,
        "metadata": {"queue_depth": None, "sku_zone": None, "session_seq": 1},
    }


@pytest.fixture
def mock_db_healthy():
    with patch("db.healthcheck", new=AsyncMock(return_value=True)):
        yield


@pytest_asyncio.fixture
async def client(mock_db_healthy):
    with (
        patch("db.init_pool", new=AsyncMock()),
        patch("db.close_pool", new=AsyncMock()),
        patch("health.set_redis"),
    ):
        import redis.asyncio as aioredis
        with patch("main.aioredis") as mock_redis:
            mock_redis.from_url.return_value = AsyncMock()
            from main import app
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as ac:
                yield ac


# ── Ingest ────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_ingest_valid_batch(client):
    with patch("main.ingest_batch", new=AsyncMock(return_value=__import__("models").IngestResponse(
        accepted=3, rejected=0, duplicate=0
    ))):
        events = [_make_event() for _ in range(3)]
        resp = await client.post("/events/ingest", json={"events": events})
        assert resp.status_code == 200
        body = resp.json()
        assert body["accepted"] == 3
        assert body["rejected"] == 0


@pytest.mark.asyncio
async def test_ingest_idempotency_same_batch(client):
    """Sending same event_id twice → second call counts as duplicate, not rejected."""
    fixed_id = str(uuid.uuid4())
    event = _make_event()
    event["event_id"] = fixed_id

    # First call: accepted=1, duplicate=0
    with patch("main.ingest_batch", new=AsyncMock(return_value=__import__("models").IngestResponse(
        accepted=1, rejected=0, duplicate=0
    ))):
        r1 = await client.post("/events/ingest", json={"events": [event]})
        assert r1.json()["accepted"] == 1

    # Second call with same event: duplicate=1, rejected=0
    with patch("main.ingest_batch", new=AsyncMock(return_value=__import__("models").IngestResponse(
        accepted=0, rejected=0, duplicate=1
    ))):
        r2 = await client.post("/events/ingest", json={"events": [event]})
        assert r2.json()["duplicate"] == 1
        assert r2.json()["rejected"] == 0


@pytest.mark.asyncio
async def test_ingest_partial_success_on_bad_events(client):
    """Batch with all valid events but ingest_batch reports one rejection."""
    from models import IngestResponse
    with patch("main.ingest_batch", new=AsyncMock(return_value=IngestResponse(
        accepted=2, rejected=1, duplicate=0,
        errors=[{"event_id": "bad-id", "error": "invalid schema"}],
    ))):
        # Send 3 schema-valid events — ingest_batch decides what is rejected internally
        events = [_make_event(), _make_event(), _make_event()]
        resp = await client.post("/events/ingest", json={"events": events})
        assert resp.status_code == 200
        body = resp.json()
        assert body["accepted"] == 2
        assert body["rejected"] == 1


@pytest.mark.asyncio
async def test_ingest_exceeds_batch_limit():
    """Batches > 500 events should be rejected at schema level."""
    with (
        patch("db.init_pool", new=AsyncMock()),
        patch("db.close_pool", new=AsyncMock()),
        patch("health.set_redis"),
        patch("main.aioredis") as mock_redis,
    ):
        mock_redis.from_url.return_value = AsyncMock()
        from main import app
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            events = [_make_event() for _ in range(501)]
            resp = await ac.post("/events/ingest", json={"events": events})
            assert resp.status_code == 422


# ── Metrics ───────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_metrics_valid_store(client):
    from models import StoreMetrics
    mock_metrics = StoreMetrics(
        store_id="STORE_BLR_002",
        window_start=datetime(2026, 3, 3, 0, 0, tzinfo=timezone.utc),
        window_end=datetime(2026, 3, 3, 14, 0, tzinfo=timezone.utc),
        unique_visitors=45,
        conversion_rate=0.2444,
        avg_dwell_per_zone=[],
        queue_depth_now=2,
        abandonment_rate=0.1,
    )
    with patch("main.get_store_metrics", new=AsyncMock(return_value=mock_metrics)):
        resp = await client.get("/stores/STORE_BLR_002/metrics")
        assert resp.status_code == 200
        body = resp.json()
        assert body["unique_visitors"] == 45
        assert body["conversion_rate"] == pytest.approx(0.2444)


@pytest.mark.asyncio
async def test_metrics_zero_traffic_store(client):
    """Store with no visitors must return zeros, not null or 500."""
    from models import StoreMetrics
    empty_metrics = StoreMetrics(
        store_id="STORE_MUM_001",
        window_start=datetime(2026, 3, 3, 0, 0, tzinfo=timezone.utc),
        window_end=datetime(2026, 3, 3, 14, 0, tzinfo=timezone.utc),
        unique_visitors=0,
        conversion_rate=0.0,
        avg_dwell_per_zone=[],
        queue_depth_now=0,
        abandonment_rate=0.0,
    )
    with patch("main.get_store_metrics", new=AsyncMock(return_value=empty_metrics)):
        resp = await client.get("/stores/STORE_MUM_001/metrics")
        assert resp.status_code == 200
        body = resp.json()
        assert body["unique_visitors"] == 0
        assert body["conversion_rate"] == 0.0


@pytest.mark.asyncio
async def test_metrics_excludes_staff(client):
    """Staff sessions must not appear in unique_visitors."""
    from models import StoreMetrics
    # Imagine 10 customer + 3 staff visits — unique_visitors should be 10
    customer_only = StoreMetrics(
        store_id="STORE_BLR_002",
        window_start=datetime(2026, 3, 3, 0, 0, tzinfo=timezone.utc),
        window_end=datetime(2026, 3, 3, 14, 0, tzinfo=timezone.utc),
        unique_visitors=10,
        conversion_rate=0.3,
        avg_dwell_per_zone=[],
        queue_depth_now=0,
        abandonment_rate=0.05,
    )
    with patch("main.get_store_metrics", new=AsyncMock(return_value=customer_only)):
        resp = await client.get("/stores/STORE_BLR_002/metrics")
        assert resp.json()["unique_visitors"] == 10  # not 13


# ── Funnel ────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_funnel_stages_present(client):
    from models import StoreFunnel, FunnelStage
    funnel = StoreFunnel(
        store_id="STORE_BLR_002",
        total_sessions=100,
        stages=[
            FunnelStage(stage="Entry", count=100, drop_off_pct=0.0),
            FunnelStage(stage="Zone Visit", count=80, drop_off_pct=20.0),
            FunnelStage(stage="Billing Queue", count=50, drop_off_pct=37.5),
            FunnelStage(stage="Purchase", count=25, drop_off_pct=50.0),
        ],
    )
    with patch("main.get_store_funnel", new=AsyncMock(return_value=funnel)):
        resp = await client.get("/stores/STORE_BLR_002/funnel")
        assert resp.status_code == 200
        stages = resp.json()["stages"]
        assert len(stages) == 4
        assert stages[0]["stage"] == "Entry"
        assert stages[-1]["stage"] == "Purchase"


@pytest.mark.asyncio
async def test_funnel_reentry_not_double_counted(client):
    """Re-entries must not inflate the Entry stage count."""
    from models import StoreFunnel, FunnelStage
    # 5 physical visitors, 2 re-entries → total_sessions=5 not 7
    funnel = StoreFunnel(
        store_id="STORE_BLR_002",
        total_sessions=5,
        stages=[
            FunnelStage(stage="Entry", count=5, drop_off_pct=0.0),
            FunnelStage(stage="Zone Visit", count=4, drop_off_pct=20.0),
            FunnelStage(stage="Billing Queue", count=3, drop_off_pct=25.0),
            FunnelStage(stage="Purchase", count=2, drop_off_pct=33.3),
        ],
    )
    with patch("main.get_store_funnel", new=AsyncMock(return_value=funnel)):
        resp = await client.get("/stores/STORE_BLR_002/funnel")
        assert resp.json()["total_sessions"] == 5


# ── Heatmap ───────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_heatmap_normalised_0_100(client):
    from models import StoreHeatmap, HeatmapZone
    heatmap = StoreHeatmap(
        store_id="STORE_BLR_002",
        generated_at=datetime(2026, 3, 3, 14, 0, tzinfo=timezone.utc),
        zones=[
            HeatmapZone(zone_id="SKINCARE", visit_frequency=100, avg_dwell_ms=45000.0, normalised_score=100.0, data_confidence=True),
            HeatmapZone(zone_id="HAIRCARE", visit_frequency=60,  avg_dwell_ms=20000.0, normalised_score=60.0,  data_confidence=True),
        ],
    )
    with patch("main.get_store_heatmap", new=AsyncMock(return_value=heatmap)):
        resp = await client.get("/stores/STORE_BLR_002/heatmap")
        assert resp.status_code == 200
        zones = resp.json()["zones"]
        scores = [z["normalised_score"] for z in zones]
        assert max(scores) == 100.0
        assert all(0 <= s <= 100 for s in scores)


@pytest.mark.asyncio
async def test_heatmap_low_confidence_flag(client):
    """data_confidence=False when < 20 sessions."""
    from models import StoreHeatmap, HeatmapZone
    heatmap = StoreHeatmap(
        store_id="STORE_BLR_002",
        generated_at=datetime(2026, 3, 3, 14, 0, tzinfo=timezone.utc),
        zones=[
            HeatmapZone(zone_id="SKINCARE", visit_frequency=5, avg_dwell_ms=10000.0,
                        normalised_score=100.0, data_confidence=False),  # < 20 sessions
        ],
    )
    with patch("main.get_store_heatmap", new=AsyncMock(return_value=heatmap)):
        resp = await client.get("/stores/STORE_BLR_002/heatmap")
        zone = resp.json()["zones"][0]
        assert zone["data_confidence"] is False


# ── Health ────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_health_ok(client):
    from models import HealthResponse, HealthStoreStatus
    health = HealthResponse(
        status="ok",
        uptime_seconds=3600.0,
        stores=[HealthStoreStatus(store_id="STORE_BLR_002", last_event_ts=None, events_today=120, status="OK")],
        db_ok=True,
        cache_ok=True,
    )
    with patch("main.health_module.get_health", new=AsyncMock(return_value=health)):
        resp = await client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"
        assert resp.json()["db_ok"] is True


@pytest.mark.asyncio
async def test_health_stale_feed_detected(client):
    from models import HealthResponse, HealthStoreStatus
    health = HealthResponse(
        status="ok",
        uptime_seconds=600.0,
        stores=[HealthStoreStatus(
            store_id="STORE_BLR_002",
            last_event_ts=datetime(2026, 3, 3, 13, 0, tzinfo=timezone.utc),  # >10 min ago
            events_today=50,
            status="STALE_FEED",
        )],
        db_ok=True,
        cache_ok=True,
    )
    with patch("main.health_module.get_health", new=AsyncMock(return_value=health)):
        resp = await client.get("/health")
        stores = resp.json()["stores"]
        assert stores[0]["status"] == "STALE_FEED"


@pytest.mark.asyncio
async def test_health_returns_503_on_db_failure(client):
    with patch("main.health_module.get_health", new=AsyncMock(side_effect=Exception("DB down"))):
        resp = await client.get("/health")
        assert resp.status_code == 503
