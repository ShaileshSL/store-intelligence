#!/usr/bin/env python3
"""
assertions.py — Validate the Store Intelligence API against expected behaviour.
Mirrors the style of the held-out scoring assertions.

Usage:
    python assertions.py --api-url http://localhost:8000 --store-id STORE_BLR_002

Exits 0 if all assertions pass, 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from datetime import datetime, timezone

import httpx

PASS = "✓"
FAIL = "✗"
results: list[tuple[bool, str]] = []


def assert_that(name: str, condition: bool, detail: str = "") -> None:
    results.append((condition, name))
    status = PASS if condition else FAIL
    print(f"  {status}  {name}" + (f"\n       └─ {detail}" if detail and not condition else ""))


def client(api_url: str) -> httpx.Client:
    return httpx.Client(base_url=api_url, timeout=10.0)


# ── Test helpers ───────────────────────────────────────────────────────────────

def make_event(
    store_id: str,
    event_type: str = "ENTRY",
    visitor_id: str = None,
    zone_id: str = None,
    is_staff: bool = False,
    confidence: float = 0.9,
    camera_id: str = "CAM_ENTRY_01",
    dwell_ms: int = 0,
    queue_depth: int = None,
) -> dict:
    return {
        "event_id": str(uuid.uuid4()),
        "store_id": store_id,
        "camera_id": camera_id,
        "visitor_id": visitor_id or f"VIS_{uuid.uuid4().hex[:6]}",
        "event_type": event_type,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "zone_id": zone_id,
        "dwell_ms": dwell_ms,
        "is_staff": is_staff,
        "confidence": confidence,
        "metadata": {
            "queue_depth": queue_depth,
            "sku_zone": None,
            "session_seq": 1,
        },
    }


# ── Assertion groups ───────────────────────────────────────────────────────────

def test_health(c: httpx.Client) -> None:
    print("\n── /health ──")
    r = c.get("/health")
    assert_that("health returns 200", r.status_code == 200)
    body = r.json()
    assert_that("health.status is present", "status" in body)
    assert_that("health.db_ok is boolean", isinstance(body.get("db_ok"), bool))
    assert_that("health.cache_ok is boolean", isinstance(body.get("cache_ok"), bool))
    assert_that("health.stores is a list", isinstance(body.get("stores"), list))


def test_ingest(c: httpx.Client, store_id: str) -> None:
    print("\n── POST /events/ingest ──")

    # Basic ingest
    events = [make_event(store_id) for _ in range(5)]
    r = c.post("/events/ingest", json={"events": events})
    assert_that("ingest returns 200", r.status_code == 200)
    body = r.json()
    assert_that("ingest.accepted == 5", body.get("accepted") == 5, str(body))
    assert_that("ingest.rejected == 0", body.get("rejected") == 0, str(body))

    # Idempotency: same batch again → all duplicates, zero rejected
    r2 = c.post("/events/ingest", json={"events": events})
    body2 = r2.json()
    assert_that("idempotent: duplicate == 5 on replay", body2.get("duplicate") == 5, str(body2))
    assert_that("idempotent: rejected == 0 on replay", body2.get("rejected") == 0, str(body2))

    # Batch size limit
    oversized = [make_event(store_id) for _ in range(501)]
    r3 = c.post("/events/ingest", json={"events": oversized})
    assert_that("batch > 500 returns 422", r3.status_code == 422)

    # Partial success: one invalid event
    mixed = [make_event(store_id), {"bad": "event"}]
    r4 = c.post("/events/ingest", json={"events": mixed})
    assert_that("partial success returns 200", r4.status_code == 200)


def test_metrics(c: httpx.Client, store_id: str) -> None:
    print("\n── GET /stores/{id}/metrics ──")

    # Seed some events first
    visitor = f"VIS_{uuid.uuid4().hex[:6]}"
    events = [
        make_event(store_id, "ENTRY", visitor_id=visitor),
        make_event(store_id, "ZONE_ENTER", visitor_id=visitor, zone_id="SKINCARE"),
        make_event(store_id, "EXIT", visitor_id=visitor),
    ]
    c.post("/events/ingest", json={"events": events})

    r = c.get(f"/stores/{store_id}/metrics")
    assert_that("metrics returns 200", r.status_code == 200)
    body = r.json()

    assert_that("metrics has unique_visitors", "unique_visitors" in body)
    assert_that("metrics has conversion_rate", "conversion_rate" in body)
    assert_that("metrics has queue_depth_now", "queue_depth_now" in body)
    assert_that("metrics has abandonment_rate", "abandonment_rate" in body)
    assert_that("unique_visitors >= 0", body["unique_visitors"] >= 0)
    assert_that(
        "conversion_rate is between 0 and 1",
        0.0 <= body["conversion_rate"] <= 1.0,
        f"got {body['conversion_rate']}",
    )

    # Staff should be excluded
    staff_visitor = f"STAFF_{uuid.uuid4().hex[:6]}"
    staff_events = [make_event(store_id, "ENTRY", visitor_id=staff_visitor, is_staff=True)]
    c.post("/events/ingest", json={"events": staff_events})

    r2 = c.get(f"/stores/{store_id}/metrics")
    body2 = r2.json()
    # unique_visitors should not have increased due to staff entry
    assert_that(
        "staff entry does not inflate unique_visitors",
        body2["unique_visitors"] == body["unique_visitors"],
        f"before={body['unique_visitors']} after={body2['unique_visitors']}",
    )


def test_funnel(c: httpx.Client, store_id: str) -> None:
    print("\n── GET /stores/{id}/funnel ──")
    r = c.get(f"/stores/{store_id}/funnel")
    assert_that("funnel returns 200", r.status_code == 200)
    body = r.json()
    assert_that("funnel has stages", "stages" in body)
    assert_that("funnel has 4 stages", len(body.get("stages", [])) == 4)
    stage_names = [s["stage"] for s in body.get("stages", [])]
    assert_that("funnel stages are Entry/Zone Visit/Billing Queue/Purchase",
                stage_names == ["Entry", "Zone Visit", "Billing Queue", "Purchase"],
                str(stage_names))
    for stage in body.get("stages", []):
        assert_that(f"stage {stage['stage']} has non-negative count", stage["count"] >= 0)
        assert_that(f"stage {stage['stage']} drop_off_pct is 0–100", 0 <= stage["drop_off_pct"] <= 100)


def test_heatmap(c: httpx.Client, store_id: str) -> None:
    print("\n── GET /stores/{id}/heatmap ──")

    # Seed zone events
    visitor = f"VIS_{uuid.uuid4().hex[:6]}"
    zone_events = [
        make_event(store_id, "ZONE_ENTER", visitor_id=visitor, zone_id="SKINCARE"),
        make_event(store_id, "ZONE_DWELL", visitor_id=visitor, zone_id="SKINCARE", dwell_ms=45000),
    ]
    c.post("/events/ingest", json={"events": zone_events})

    r = c.get(f"/stores/{store_id}/heatmap")
    assert_that("heatmap returns 200", r.status_code == 200)
    body = r.json()
    assert_that("heatmap has zones", "zones" in body)
    if body["zones"]:
        scores = [z["normalised_score"] for z in body["zones"]]
        assert_that("heatmap max normalised_score == 100", max(scores) == 100.0, str(scores))
        assert_that("all scores 0–100", all(0 <= s <= 100 for s in scores))
        for z in body["zones"]:
            assert_that(f"zone {z['zone_id']} has data_confidence field",
                        "data_confidence" in z)


def test_anomalies(c: httpx.Client, store_id: str) -> None:
    print("\n── GET /stores/{id}/anomalies ──")
    r = c.get(f"/stores/{store_id}/anomalies")
    assert_that("anomalies returns 200", r.status_code == 200)
    body = r.json()
    assert_that("anomalies is a list", isinstance(body, list))
    for a in body:
        assert_that(f"anomaly has severity", "severity" in a)
        assert_that(f"severity is INFO/WARN/CRITICAL", a["severity"] in ("INFO", "WARN", "CRITICAL"))
        assert_that(f"anomaly has suggested_action", len(a.get("suggested_action", "")) > 0)


def test_zero_traffic_store(c: httpx.Client) -> None:
    print("\n── Zero-traffic store ──")
    # Use a store with no seeded data
    ghost_store = "STORE_GHOST_999"
    r = c.get(f"/stores/{ghost_store}/metrics")
    assert_that("zero-traffic store returns 200 (not 404/500)", r.status_code == 200)
    body = r.json()
    assert_that("zero-traffic unique_visitors == 0", body.get("unique_visitors") == 0)
    assert_that("zero-traffic conversion_rate == 0", body.get("conversion_rate") == 0.0)


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--store-id", default="STORE_BLR_002")
    args = parser.parse_args()

    print(f"\nStore Intelligence Assertion Suite")
    print(f"API: {args.api_url}  Store: {args.store_id}")
    print("=" * 55)

    with client(args.api_url) as c:
        test_health(c)
        test_ingest(c, args.store_id)
        test_metrics(c, args.store_id)
        test_funnel(c, args.store_id)
        test_heatmap(c, args.store_id)
        test_anomalies(c, args.store_id)
        test_zero_traffic_store(c)

    passed = sum(1 for ok, _ in results if ok)
    failed = sum(1 for ok, _ in results if not ok)
    total = len(results)

    print(f"\n{'=' * 55}")
    print(f"Results: {passed}/{total} passed", end="")
    if failed:
        print(f"  ·  {failed} FAILED")
        for ok, name in results:
            if not ok:
                print(f"  {FAIL}  {name}")
    else:
        print("  ·  All passed ✓")

    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
