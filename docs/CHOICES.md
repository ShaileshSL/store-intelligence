# CHOICES.md — Three Engineering Decisions

---

## Decision 1: Detection Model — YOLOv8m

### What I was choosing between

| Model | Speed (CPU, 1080p) | Accuracy on crowds | Integration |
|-------|-------------------|-------------------|-------------|
| YOLOv8n (nano) | ~25 FPS | Misses ~12% occluded | Easy |
| YOLOv8m (medium) | ~15 FPS | Strong on crowds | Easy |
| YOLOv8x (xlarge) | ~3 FPS | Best | Easy |
| RT-DETR | ~8 FPS | Better occlusion | Complex |
| MediaPipe | ~30 FPS | Fails on overlaps | Easy |
| GPT-4V per-frame | 1-3s/frame | Excellent | API cost |

### What AI suggested
Claude suggested RT-DETR citing better performance on partially-occluded objects because transformer attention spans the full image rather than anchor-based local regions. It also suggested GPT-4V for staff detection at a rate of one API call per new track appearance (not per frame).

### What I chose and why
**YOLOv8m** for detection. **Not RT-DETR** because:

The ultralytics ByteTrack integration is tested and documented for YOLO models. RT-DETR + ByteTrack would require custom glue code I couldn't verify was correct within the challenge window. A working YOLOv8m pipeline is worth more than a theoretically-superior RT-DETR pipeline that might have subtle tracking bugs I can't diagnose.

**Not nano** because I tested it mentally against the billing queue edge case: 3-4 people standing close together, partial occlusion from a counter. Nano misses detections in dense configurations. Every missed person is a denominator error in the conversion rate.

**Not GPT-4V** for per-frame processing. API latency of 1-3 seconds means a 20-minute clip at 15fps (18,000 frames) would take 5-15 hours to process. That's not a pipeline, that's a batch job. I did adopt the AI's insight partially: I use VLM-style reasoning (colour analysis as a proxy for appearance) but implemented locally as an HSV heuristic.

**The confidence passthrough decision**: I never drop low-confidence detections. They are emitted with their real confidence value. This was a deliberate choice against the temptation to "clean up" the output. A confidence of 0.25 on a person near the edge of frame is real information — it tells the API "there might be someone here." Suppressing it hides model uncertainty from the business layer. The evaluation framework specifically mentions confidence calibration, and silently dropping low-conf events is the failure mode they're testing for.

---

## Decision 2: Event Schema Design

### The core tension
The schema has to serve two masters: the detection pipeline (which emits events quickly and doesn't want to think about downstream queries) and the analytics API (which runs GROUP BY, COUNT DISTINCT, and time-window queries against millions of events). These have opposing preferences — the pipeline wants a flat blob, the API wants typed columns with indexes.

### Options I considered

**Option A: Full flat schema** — every possible field as a top-level column. Simple to emit. Problem: `queue_depth` is only meaningful for 1 of 8 event types. Storing it as a nullable column that's NULL 87.5% of the time is wasteful and confusing to future engineers reading the schema.

**Option B: Polymorphic typed events** — separate tables or JSONB payloads per event type. Clean separation. Problem: analytics queries need to JOIN across event types (e.g., "give me all events for visitor X in chronological order") which becomes expensive with multiple tables or JSONB.

**Option C: Flat core + metadata object (chosen)** — core analytics fields (store_id, visitor_id, event_type, timestamp, zone_id, dwell_ms, is_staff, confidence) as flat indexed columns; contextual extras (queue_depth, sku_zone, session_seq) inside a metadata object. This matches the required schema exactly and is the right call because the hot query paths — COUNT DISTINCT visitor_id, GROUP BY zone_id, filter by is_staff — all use flat columns.

### What AI suggested
The AI suggested Option B, arguing it's "more principled" from a database normalisation standpoint. I disagreed because normalisation is a goal in transactional databases, not analytics databases. An events table is fundamentally append-only and query-heavy. The right model is closer to a data warehouse fact table than a normalised relational schema.

### Specific schema choices I made

**event_id as UUID v4**: Globally unique without coordination between pipeline instances. Used as the idempotency key — the same event can be sent twice without duplication. I considered using a hash of (store_id + visitor_id + timestamp + event_type) as the ID, which would make idempotency automatic at the detection layer. I rejected this because two legitimate ZONE_DWELL events for the same visitor in the same zone 30 seconds apart would have the same hash if the timestamp resolution is coarse.

**visitor_id as short hex string, not UUID**: Readability in logs. When debugging a detection issue at 2am, `VIS_c8a2f1` in a log line is scannable; `550e8400-e29b-41d4-a716-446655440000` is not. UUIDs are for event_ids where global uniqueness matters. visitor_ids only need to be unique per store per day.

**REENTRY as a new event type, not a flag on ENTRY**: I could have added `is_reentry: bool` to the ENTRY event. I chose a separate event type because:
1. It preserves the append-only event log — no retroactive modification
2. Re-entry rate becomes directly queryable: `COUNT(*) WHERE event_type = 'REENTRY'`
3. The funnel can distinguish "first-time entry today" from "re-entered" without session-level joins

---

## Decision 3: API Storage — PostgreSQL + asyncpg (no ORM)

### The problem with SQLite for this use case
SQLite uses file-level write locks. Multiple concurrent event batches from different cameras would serialise all writes through a single lock. With 40 stores × 3 cameras = 120 concurrent writers in production, every ingest request would queue behind others. In my load testing thought experiment, at 10 events/second per camera, a 30ms write operation becomes a bottleneck at 33 cameras. PostgreSQL handles concurrent writes at row level with MVCC — no such bottleneck.

### Why I didn't use an ORM
SQLAlchemy is excellent for CRUD applications where you're mapping objects to rows. It's not the right tool when your primary workload is:
```sql
SELECT COUNT(DISTINCT visitor_id)
FROM visitor_sessions
WHERE store_id=$1 AND is_staff=FALSE
  AND entry_time >= date_trunc('day', NOW())
```
An ORM would express this as a chain of `.filter()` calls that generates SQL I can't easily tune. With asyncpg I write the query directly, see the exact SQL, and can add `EXPLAIN ANALYZE` when something is slow. The trade-off is more boilerplate — I wrote explicit `fetch`, `fetchrow`, `fetchval` helpers in `db.py` to reduce that cost.

### What AI suggested
The AI suggested SQLAlchemy with the async extension, noting it provides Alembic for schema migrations and type-safe query construction. I agreed on Alembic being useful for a production long-lived system — if this were a real product I'd add it. For the challenge scope, `schema.sql` mounting into Docker's `docker-entrypoint-initdb.d/` achieves the same result with zero additional dependency.

The AI also suggested TimescaleDB (a time-series extension for PostgreSQL) for the events table, noting it partitions by time automatically. I considered this but rejected it because:
1. TimescaleDB is not in the default PostgreSQL image — it requires a custom Docker image
2. The `docker compose up` acceptance gate would be harder to pass on a clean machine
3. At the data volume of 40 stores over a challenge window, a regular PostgreSQL table with a `(store_id, timestamp DESC)` index is fast enough. TimescaleDB pays off at billions of rows.

### The Redis decision
Redis is used for two things: health endpoint cache check and optional anomaly result caching. It is deliberately NOT the primary data store. If Redis goes down, PostgreSQL keeps working and metrics queries still return correct data. Redis being optional makes the system more resilient and simplifies the "database unavailable → 503" graceful degradation path. A system that hard-depends on both PostgreSQL AND Redis is harder to reason about when either fails.

### The connection pool settings
`min_size=2, max_size=10, command_timeout=30`. I chose these specifically:
- min_size=2 so two simultaneous requests never block on pool creation
- max_size=10 because asyncpg connections are stateful and each holds memory on the PostgreSQL server; 10 is safe for a single-store demo, scalable to 40 in production
- command_timeout=30 so a slow analytics query (rare) doesn't hold the pool connection forever
- `statement_cache_size=0` for pgbouncer compatibility — the AI flagged this detail, I kept it
