# Store Intelligence System
**Purplle Tech Challenge 2026 — Round 2**

End-to-end pipeline: Raw CCTV footage → Detection → Events → Live Analytics API → Dashboard

---

## Reviewer Quick Start (5 commands, ~3 minutes)

```bash
# 1. Clone
git clone <repo-url> store-intelligence && cd store-intelligence

# 2. Start all services (API + PostgreSQL + Redis + Dashboard)
docker compose up -d

# 3. Wait ~20s for DB to initialise, then verify
curl http://localhost:8000/health

# 4. Seed sample events (works without footage for API testing)
python assertions.py --api-url http://localhost:8000 --store-id ST1008

# 5. Open dashboard
open http://localhost:3000
```

**API Docs (Swagger UI):** http://localhost:8000/docs

---

## Running with Real CCTV Footage

### Step 1 — Create dataset folder
```bash
./setup_dataset.sh
```

### Step 2 — Copy footage
```
dataset/clips/ST1008__CAM_ENTRY_01.mp4
dataset/clips/ST1008__CAM_FLOOR_01.mp4
dataset/clips/ST1008__CAM_BILLING_01.mp4
```
Filename format: `{STORE_ID}__{CAMERA_ID}.mp4` (double underscore)

### Step 3 — Load POS transactions
```bash
curl -X POST http://localhost:8000/pos/load \
     -F "file=@dataset/pos_transactions.csv"
```

### Step 4 — Run detection pipeline
```bash
# Install pipeline deps (Python 3.10+)
pip install -r pipeline/requirements.txt

# Process all clips (batch mode — events saved to events_output/ then pushed to API)
./pipeline/run.sh --dataset ./dataset --api-url http://localhost:8000

# OR live mode (events streamed to API in real time as video is processed)
./pipeline/run.sh --dataset ./dataset --api-url http://localhost:8000 --live
```

### Step 5 — Trigger POS correlation
```bash
curl -X POST http://localhost:8000/pos/correlate/ST1008
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/events/ingest` | Ingest up to 500 events. Idempotent by event_id |
| GET  | `/stores/{id}/metrics` | Live KPIs: visitors, conversion rate, queue depth, abandonment |
| GET  | `/stores/{id}/funnel` | Entry → Zone Visit → Billing → Purchase with drop-off % |
| GET  | `/stores/{id}/heatmap` | Zone visit frequency + avg dwell, normalised 0–100 |
| GET  | `/stores/{id}/anomalies` | Active anomalies: queue spike, conversion drop, dead zone, stale feed |
| GET  | `/health` | Service status + per-store feed lag (STALE_FEED if > 10 min) |
| POST | `/pos/load` | Upload pos_transactions.csv |
| POST | `/pos/correlate/{id}` | Match POS transactions to billing-zone sessions |

### Quick API test
```bash
# Ingest a test event
curl -X POST http://localhost:8000/events/ingest \
  -H "Content-Type: application/json" \
  -d '{"events": [{
    "event_id": "550e8400-e29b-41d4-a716-446655440000",
    "store_id": "ST1008",
    "camera_id": "CAM_ENTRY_01",
    "visitor_id": "VIS_c8a2f1",
    "event_type": "ENTRY",
    "timestamp": "2026-03-03T14:22:10Z",
    "zone_id": null,
    "dwell_ms": 0,
    "is_staff": false,
    "confidence": 0.91,
    "metadata": {"queue_depth": null, "sku_zone": null, "session_seq": 1}
  }]}'

# Get metrics
curl http://localhost:8000/stores/ST1008/metrics | python -m json.tool
```

---

## Running Tests

```bash
# Install test deps
pip install pytest pytest-asyncio httpx

# Run all tests (32 tests)
pytest tests/ -v

# With coverage report
pytest tests/ -v --cov=app --cov-report=term-missing
```

## Validate against assertions suite
```bash
python assertions.py --api-url http://localhost:8000 --store-id ST1008
```

---

## Architecture Overview

```
pipeline/          CCTV detection (YOLOv8m + ByteTrack)
  detect.py        Main detection + tracking + zone classification
  tracker.py       ByteTrack wrapper with centroid fallback
  emit.py          Event schema builder + JSONL/API emitter
  run.sh           One command to process all clips

app/               FastAPI REST API
  main.py          Routes + structured logging middleware
  models.py        Pydantic event schema (validates all inputs)
  ingestion.py     Ingest, dedup, session materialisation
  metrics.py       Real-time KPI + heatmap computation
  anomalies.py     Queue spike, conversion drop, dead zone, stale feed
  health.py        Feed health + STALE_FEED detection
  db.py            asyncpg connection pool
  schema.sql       PostgreSQL schema (auto-runs on first boot)

tests/             Pytest suite — 32 tests, >70% coverage
dashboard/         Live HTML/JS dashboard — http://localhost:3000
docs/
  DESIGN.md        Full architecture + AI-assisted decisions
  CHOICES.md       3 decisions: model, schema, API — with full reasoning
```

---

## Stopping

```bash
docker compose down        # stop, keep data
docker compose down -v     # stop and wipe database
```
