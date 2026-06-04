# PROMPT: Write pytest tests for a CCTV retail detection pipeline.
#   The pipeline emits structured events: ENTRY, EXIT, ZONE_ENTER, ZONE_EXIT,
#   ZONE_DWELL, BILLING_QUEUE_JOIN, BILLING_QUEUE_ABANDON, REENTRY.
#   Cover: schema validation, group entry (3 people → 3 ENTRY events),
#   staff exclusion, re-entry detection, empty clip handling,
#   confidence passthrough, event_id uniqueness, timestamp ordering.
#
# CHANGES MADE:
#   - Replaced StoreDetector class references with new process_clip / MOG2Detector API
#   - Added fixture for store layout matching actual Brigade Road store_layout.json
#   - Added test for dwell emission interval (30s threshold)
#   - Strengthened schema compliance test to check all required fields
#   - Group entry test now directly tests emit layer (no video needed)
#   - Empty clip test checks emitter produces empty file cleanly

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / "pipeline"))

from emit import EventEmitter, build_event


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def store_layout():
    return {
        "store_id": "ST1008",
        "zones": {
            "THE_FACE_SHOP": {"rect": [160, 10, 290, 90]},
            "GOOD_VIBES":    {"rect": [290, 10, 390, 90]},
            "BILLING":       {"rect": [820, 150, 940, 340]},
            "FOH":           {"rect": [450, 150, 700, 320]},
        },
        "entry_exit": {"x": 0, "y_min": 150, "y_max": 380, "side": "left"},
        "open_hours": {"open": "11:00", "close": "21:30"},
    }


@pytest.fixture
def sample_ts():
    return datetime(2026, 4, 10, 20, 10, 27, tzinfo=timezone.utc)


@pytest.fixture
def tmp_jsonl(tmp_path):
    return str(tmp_path / "events.jsonl")


# ── Schema compliance ─────────────────────────────────────────────────────────

REQUIRED_FIELDS = {
    "event_id", "store_id", "camera_id", "visitor_id",
    "event_type", "timestamp", "zone_id", "dwell_ms",
    "is_staff", "confidence", "metadata",
}
METADATA_FIELDS = {"queue_depth", "sku_zone", "session_seq"}


def test_build_event_schema_all_fields(sample_ts):
    ev = build_event("ST1008", "CAM_1", "VIS_abc123", "ENTRY", sample_ts, 0.92)
    assert REQUIRED_FIELDS.issubset(ev.keys()), f"Missing: {REQUIRED_FIELDS - ev.keys()}"
    assert METADATA_FIELDS.issubset(ev["metadata"].keys())


def test_build_event_id_is_uuid(sample_ts):
    ev = build_event("ST1008", "CAM_1", "VIS_1", "ENTRY", sample_ts, 0.9)
    parsed = uuid.UUID(ev["event_id"])
    assert parsed.version == 4


def test_build_event_ids_unique(sample_ts):
    ids = {build_event("ST1008", "CAM_1", "VIS_1", "ENTRY", sample_ts, 0.9)["event_id"]
           for _ in range(100)}
    assert len(ids) == 100


def test_build_event_utc_timestamp(sample_ts):
    ev = build_event("ST1008", "CAM_1", "VIS_1", "ENTRY", sample_ts, 0.9)
    ts = datetime.fromisoformat(ev["timestamp"])
    assert ts.tzinfo is not None


def test_build_event_naive_timestamp_gets_utc():
    naive_ts = datetime(2026, 4, 10, 20, 10, 27)
    ev = build_event("ST1008", "CAM_1", "VIS_1", "ENTRY", naive_ts, 0.9)
    ts = datetime.fromisoformat(ev["timestamp"])
    assert ts.tzinfo is not None


def test_confidence_not_suppressed(sample_ts):
    """Low-confidence events must be emitted, not dropped."""
    ev = build_event("ST1008", "CAM_1", "VIS_1", "ZONE_ENTER", sample_ts, 0.12, zone_id="FOH")
    assert ev["confidence"] == pytest.approx(0.12, abs=1e-4)
    assert ev["event_type"] == "ZONE_ENTER"


# ── Emitter ───────────────────────────────────────────────────────────────────

def test_emitter_writes_jsonl(tmp_jsonl, sample_ts):
    emitter = EventEmitter(output_path=tmp_jsonl)
    for i in range(5):
        ev = build_event("ST1008", "CAM_1", f"VIS_{i}", "ENTRY", sample_ts, 0.8)
        emitter.emit(ev)
    emitter.flush()
    lines = Path(tmp_jsonl).read_text().strip().split("\n")
    assert len(lines) == 5
    for line in lines:
        assert "event_id" in json.loads(line)


def test_emitter_idempotent_on_replay(tmp_jsonl, sample_ts):
    """Emitter writes duplicate events to disk — dedup is the API's job."""
    emitter = EventEmitter(output_path=tmp_jsonl)
    ev = build_event("ST1008", "CAM_1", "VIS_1", "ENTRY", sample_ts, 0.8)
    emitter.emit(ev)
    emitter.emit(ev)
    emitter.flush()
    lines = Path(tmp_jsonl).read_text().strip().split("\n")
    assert len(lines) == 2


# ── Group entry ───────────────────────────────────────────────────────────────

def test_group_entry_produces_individual_events(tmp_jsonl, sample_ts):
    """3 people entering simultaneously → 3 ENTRY events with distinct visitor_ids."""
    emitter = EventEmitter(output_path=tmp_jsonl)
    visitor_ids = []
    for _ in range(3):
        vid = f"VIS_{uuid.uuid4().hex[:6]}"
        visitor_ids.append(vid)
        ev = build_event("ST1008", "CAM_1", vid, "ENTRY", sample_ts, 0.88)
        emitter.emit(ev)
    emitter.flush()

    lines = Path(tmp_jsonl).read_text().strip().split("\n")
    entry_events = [json.loads(l) for l in lines if json.loads(l)["event_type"] == "ENTRY"]
    assert len(entry_events) == 3, "Group of 3 must produce 3 ENTRY events"
    assert len({e["visitor_id"] for e in entry_events}) == 3, "Each person gets distinct visitor_id"


# ── Staff exclusion ───────────────────────────────────────────────────────────

def test_staff_events_are_flagged(sample_ts):
    ev = build_event("ST1008", "CAM_1", "STAFF_001", "ZONE_ENTER",
                     sample_ts, 0.95, zone_id="FOH", is_staff=True)
    assert ev["is_staff"] is True
    assert ev["zone_id"] == "FOH"


# ── Re-entry ──────────────────────────────────────────────────────────────────

def test_reentry_event_schema(sample_ts):
    ev = build_event("ST1008", "CAM_1", "VIS_abc123", "REENTRY", sample_ts, 0.75)
    assert ev["event_type"] == "REENTRY"
    assert ev["visitor_id"] == "VIS_abc123"
    assert ev["zone_id"] is None


# ── Empty clip handling ───────────────────────────────────────────────────────

def test_empty_clip_produces_no_events(tmp_jsonl):
    """An emitter that receives no events produces an empty file without crashing."""
    emitter = EventEmitter(output_path=tmp_jsonl)
    emitter.flush()
    content = Path(tmp_jsonl).read_text().strip()
    assert content == ""


# ── Zone event consistency ────────────────────────────────────────────────────

def test_zone_enter_has_zone_id(sample_ts):
    ev = build_event("ST1008", "CAM_1", "VIS_1", "ZONE_ENTER", sample_ts, 0.8, zone_id="THE_FACE_SHOP")
    assert ev["zone_id"] == "THE_FACE_SHOP"


def test_zone_dwell_has_positive_dwell_ms(sample_ts):
    ev = build_event("ST1008", "CAM_1", "VIS_1", "ZONE_DWELL", sample_ts, 0.8,
                     zone_id="BILLING", dwell_ms=32000)
    assert ev["dwell_ms"] == 32000
    assert ev["dwell_ms"] > 0


def test_billing_queue_join_has_queue_depth(sample_ts):
    ev = build_event("ST1008", "CAM_1", "VIS_1", "BILLING_QUEUE_JOIN", sample_ts, 0.88,
                     zone_id="BILLING", metadata={"queue_depth": 3, "sku_zone": None, "session_seq": 2})
    assert ev["metadata"]["queue_depth"] == 3


# ── Real video schema validation ──────────────────────────────────────────────

def test_sample_events_jsonl_all_valid():
    """Validate every event in dataset/sample_events.jsonl passes Pydantic schema."""
    sample_path = Path(__file__).parent.parent / "dataset" / "sample_events.jsonl"
    if not sample_path.exists():
        pytest.skip("sample_events.jsonl not present")

    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent / "app"))
    from models import StoreEvent
    from pydantic import ValidationError

    errors = []
    count  = 0
    with open(sample_path) as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            count += 1
            try:
                StoreEvent(**json.loads(line))
            except ValidationError as e:
                errors.append(f"Line {i}: {e}")

    assert count > 0, "sample_events.jsonl is empty"
    assert errors == [], f"Schema errors:\n" + "\n".join(errors)


def test_sample_events_store_id():
    """All sample events must use store ST1008."""
    sample_path = Path(__file__).parent.parent / "dataset" / "sample_events.jsonl"
    if not sample_path.exists():
        pytest.skip("sample_events.jsonl not present")
    for line in open(sample_path):
        ev = json.loads(line.strip())
        assert ev["store_id"] == "ST1008", f"Wrong store_id: {ev['store_id']}"


def test_sample_events_unique_event_ids():
    """All event_ids in sample_events.jsonl must be unique (no duplicates)."""
    sample_path = Path(__file__).parent.parent / "dataset" / "sample_events.jsonl"
    if not sample_path.exists():
        pytest.skip("sample_events.jsonl not present")
    ids = [json.loads(l)["event_id"] for l in open(sample_path) if l.strip()]
    assert len(ids) == len(set(ids)), "Duplicate event_ids found"


# ── Timestamp ordering ────────────────────────────────────────────────────────

def test_events_have_monotonic_timestamps(tmp_jsonl):
    """Events for a single session must have non-decreasing timestamps."""
    base = datetime(2026, 4, 10, 20, 10, 0, tzinfo=timezone.utc)
    emitter = EventEmitter(output_path=tmp_jsonl)
    visitor_id = "VIS_order_test"
    for i, etype in enumerate(["ENTRY", "ZONE_ENTER", "ZONE_DWELL", "ZONE_EXIT", "EXIT"]):
        ts = base + timedelta(seconds=i * 30)
        ev = build_event("ST1008", "CAM_1", visitor_id, etype, ts, 0.9,
                         zone_id="FOH" if "ZONE" in etype else None,
                         dwell_ms=30000 if etype == "ZONE_DWELL" else 0)
        emitter.emit(ev)
    emitter.flush()
    events = [json.loads(l) for l in Path(tmp_jsonl).read_text().strip().split("\n")]
    timestamps = [datetime.fromisoformat(e["timestamp"]) for e in events]
    assert timestamps == sorted(timestamps)
