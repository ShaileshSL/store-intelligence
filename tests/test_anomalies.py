# PROMPT: Write pytest tests for a retail anomaly detection module.
#   Anomalies: BILLING_QUEUE_SPIKE (current queue > 2× 7-day avg),
#   CONVERSION_DROP (today < 70% of 7-day avg), DEAD_ZONE (0 visits in 30 min),
#   STALE_CAMERA_FEED (no events from camera in > 10 min).
#   Each anomaly has severity (INFO/WARN/CRITICAL) and suggested_action.
#   Test: anomaly fired when threshold crossed, NOT fired below threshold,
#   severity escalation, suggested_action is non-empty string.
#
# CHANGES MADE:
#   - AI generated tests that patched db.fetch at module level — this missed the
#     async context; changed to patch the individual anomaly functions directly
#   - Added test that no anomaly fires for a normal healthy store (AI missed this)
#   - Renamed AI's 'test_queue_spike_below_threshold' to be more descriptive
#   - Added severity escalation test (AI suggested 2 tiers, problem spec has 3)

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "app"))

from models import Severity


STORE_ID = "STORE_BLR_002"
NOW = datetime(2026, 3, 3, 14, 22, tzinfo=timezone.utc)


def _make_anomaly(anomaly_type: str, severity: str = "WARN") -> dict:
    return {
        "anomaly_id": f"{anomaly_type}_{STORE_ID}_202603031422",
        "store_id": STORE_ID,
        "anomaly_type": anomaly_type,
        "severity": severity,
        "detected_at": NOW.isoformat(),
        "description": f"Test anomaly: {anomaly_type}",
        "suggested_action": "Take corrective action immediately.",
        "metadata": {},
    }


# ── Queue spike ───────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_queue_spike_fires_above_threshold():
    from anomalies import _check_queue_spike
    with (
        patch("anomalies.fetchval", new=AsyncMock(side_effect=[10, 3.0])),
    ):
        # current=10, hist_avg=3.0 → 10 > 3*2=6 → spike
        result = await _check_queue_spike(STORE_ID, NOW)
        assert len(result) == 1
        assert result[0].anomaly_type == "BILLING_QUEUE_SPIKE"
        assert result[0].suggested_action != ""


@pytest.mark.asyncio
async def test_queue_spike_does_not_fire_below_threshold():
    from anomalies import _check_queue_spike
    with patch("anomalies.fetchval", new=AsyncMock(side_effect=[4, 3.0])):
        # current=4, hist_avg=3.0 → 4 < 6 → no spike
        result = await _check_queue_spike(STORE_ID, NOW)
        assert len(result) == 0


@pytest.mark.asyncio
async def test_queue_spike_no_history_still_fires_on_high_queue():
    """Even without 7-day history, a queue > 5 should always alert."""
    from anomalies import _check_queue_spike
    with patch("anomalies.fetchval", new=AsyncMock(side_effect=[8, None])):
        result = await _check_queue_spike(STORE_ID, NOW)
        assert len(result) == 1


@pytest.mark.asyncio
async def test_queue_spike_severity_critical_on_extreme():
    from anomalies import _check_queue_spike
    # current=20, hist_avg=3.0 → threshold=6, critical threshold=9, 20>9 → CRITICAL
    with patch("anomalies.fetchval", new=AsyncMock(side_effect=[20, 3.0])):
        result = await _check_queue_spike(STORE_ID, NOW)
        assert result[0].severity == Severity.CRITICAL


@pytest.mark.asyncio
async def test_queue_spike_no_current_queue_no_anomaly():
    from anomalies import _check_queue_spike
    with patch("anomalies.fetchval", new=AsyncMock(return_value=None)):
        result = await _check_queue_spike(STORE_ID, NOW)
        assert result == []


# ── Conversion drop ───────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_conversion_drop_fires_below_70pct():
    from anomalies import _check_conversion_drop
    # today: 30 visitors, 3 converted = 10%; 7-day avg = 25%
    # 10% < 70% of 25% = 17.5% → fire
    with patch("anomalies.fetchval", new=AsyncMock(side_effect=[30, 3, 0.25])):
        result = await _check_conversion_drop(STORE_ID, NOW)
        assert len(result) == 1
        assert result[0].anomaly_type == "CONVERSION_DROP"


@pytest.mark.asyncio
async def test_conversion_drop_no_fire_above_threshold():
    from anomalies import _check_conversion_drop
    # today: 30 visitors, 9 converted = 30%; 7-day avg = 35%
    # 30% > 70% of 35% = 24.5% → no fire
    with patch("anomalies.fetchval", new=AsyncMock(side_effect=[30, 9, 0.35])):
        result = await _check_conversion_drop(STORE_ID, NOW)
        assert len(result) == 0


@pytest.mark.asyncio
async def test_conversion_drop_insufficient_data_no_fire():
    """With fewer than 10 visitors, don't fire (unreliable signal)."""
    from anomalies import _check_conversion_drop
    with patch("anomalies.fetchval", new=AsyncMock(side_effect=[5, 0, 0.3])):
        result = await _check_conversion_drop(STORE_ID, NOW)
        assert result == []


@pytest.mark.asyncio
async def test_conversion_drop_no_historical_data_no_fire():
    from anomalies import _check_conversion_drop
    # No 7-day baseline → can't compute drop
    with patch("anomalies.fetchval", new=AsyncMock(side_effect=[20, 2, None])):
        result = await _check_conversion_drop(STORE_ID, NOW)
        assert result == []


# ── Dead zone ─────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_dead_zone_fires_for_silent_zone():
    from anomalies import _check_dead_zones
    with (
        patch("anomalies.fetchval", new=AsyncMock(return_value=10)),  # recent_entries
        patch("anomalies.fetch", new=AsyncMock(return_value=[
            {"zone_id": "HAIRCARE"},
        ])),
    ):
        result = await _check_dead_zones(STORE_ID, NOW)
        assert len(result) == 1
        assert result[0].anomaly_type == "DEAD_ZONE"
        assert result[0].severity == Severity.INFO


@pytest.mark.asyncio
async def test_dead_zone_no_fire_without_store_traffic():
    """Dead zone anomaly must not fire if the store itself has no recent visitors."""
    from anomalies import _check_dead_zones
    with patch("anomalies.fetchval", new=AsyncMock(return_value=1)):  # < 3 entries
        result = await _check_dead_zones(STORE_ID, NOW)
        assert result == []


@pytest.mark.asyncio
async def test_dead_zone_no_fire_all_zones_active():
    from anomalies import _check_dead_zones
    with (
        patch("anomalies.fetchval", new=AsyncMock(return_value=10)),
        patch("anomalies.fetch", new=AsyncMock(return_value=[])),  # no dead zones
    ):
        result = await _check_dead_zones(STORE_ID, NOW)
        assert result == []


# ── Stale feed ────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_stale_feed_fires_for_old_camera():
    from datetime import timedelta
    from anomalies import _check_stale_feeds
    stale_ts = NOW - timedelta(minutes=15)
    with patch("anomalies.fetch", new=AsyncMock(return_value=[
        {"camera_id": "CAM_ENTRY_01", "last_seen": stale_ts},
    ])):
        result = await _check_stale_feeds(STORE_ID, NOW)
        assert len(result) == 1
        assert result[0].severity == Severity.CRITICAL
        assert "CAM_ENTRY_01" in result[0].description


@pytest.mark.asyncio
async def test_stale_feed_no_fire_for_active_camera():
    from anomalies import _check_stale_feeds
    with patch("anomalies.fetch", new=AsyncMock(return_value=[])):
        result = await _check_stale_feeds(STORE_ID, NOW)
        assert result == []


# ── All anomaly functions return non-empty suggested_action ───────────────────

@pytest.mark.asyncio
async def test_all_anomalies_have_suggested_action():
    from anomalies import get_active_anomalies
    from datetime import timedelta
    stale_ts = NOW - timedelta(minutes=15)

    with (
        patch("anomalies.fetchval", new=AsyncMock(side_effect=[
            10,     # queue spike: current queue
            3.0,    # queue spike: hist avg
            20,     # conversion: today_total
            2,      # conversion: today_converted
            None,   # conversion: no hist → no fire
            5,      # dead zone: recent entries
        ])),
        patch("anomalies.fetch", new=AsyncMock(side_effect=[
            [{"zone_id": "HAIRCARE"}],                                         # dead zones
            [{"camera_id": "CAM_FLOOR_01", "last_seen": stale_ts}],            # stale feeds
        ])),
    ):
        anomalies = await get_active_anomalies(STORE_ID)
        for a in anomalies:
            assert a.suggested_action, f"Anomaly {a.anomaly_type} missing suggested_action"
            assert len(a.suggested_action) > 10


# ── Healthy store produces no anomalies ───────────────────────────────────────

@pytest.mark.asyncio
async def test_healthy_store_no_anomalies():
    from anomalies import get_active_anomalies

    with (
        patch("anomalies.fetchval", new=AsyncMock(side_effect=[
            2,      # queue: current queue (below threshold)
            3.0,    # queue: hist avg
            30,     # conv: today_total
            9,      # conv: today_converted (30% rate)
            0.35,   # conv: hist avg (30% > 70% of 35% = 24.5%)
            0,      # dead zone: no recent entries → no fire
        ])),
        patch("anomalies.fetch", new=AsyncMock(side_effect=[
            [],    # dead zones: none
            [],    # stale feeds: none
        ])),
    ):
        anomalies = await get_active_anomalies(STORE_ID)
        assert anomalies == []
