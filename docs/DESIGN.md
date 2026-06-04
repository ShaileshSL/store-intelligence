# DESIGN.md — Store Intelligence System

## My Approach to the Problem

When I first read this challenge, the instinct was to jump straight into YOLOv8 and FastAPI boilerplate. I deliberately paused and mapped the failure modes first. The north star metric is **conversion rate = unique purchasing visitors / unique total visitors**. Every error in this system either inflates the denominator (double-counting re-entries, counting staff) or deflates the numerator (missing billing zone correlation). I designed each stage to minimise those two specific errors, not to maximise detection accuracy in general.

---

## Full System Architecture

```
CCTV Clips (MP4, RTSP)
        │
        ▼
┌──────────────────────────────────────────────┐
│  pipeline/detect.py                          │
│                                              │
│  cv2.VideoCapture → YOLOv8m (person only)   │
│       → ByteTrack (track continuity)         │
│       → HSV torso classifier (staff flag)    │
│       → Zone rect mapping                    │
│       → Re-ID (IoU + exit window)            │
│       → EventEmitter → .jsonl / API          │
└──────────────────────────────────────────────┘
        │  POST /events/ingest (batch 100)
        ▼
┌──────────────────────────────────────────────┐
│  app/ingestion.py                            │
│                                              │
│  Schema validation (Pydantic)                │
│  Dedup by event_id (UUID primary key)        │
│  Upsert visitor_sessions table               │
│  Update feed_health per store                │
└──────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────┐
│  PostgreSQL                                  │
│                                              │
│  events (append-only, indexed on store+ts)   │
│  visitor_sessions (materialised, live-update)│
│  pos_transactions (correlated via 5-min window)│
│  feed_health (last seen per store)           │
└──────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────┐
│  app/main.py  FastAPI                        │
│                                              │
│  /metrics  → real-time KPIs                  │
│  /funnel   → session-based funnel            │
│  /heatmap  → zone dwell heatmap              │
│  /anomalies→ spike/drop/dead/stale detectors │
│  /health   → feed lag monitoring             │
│  /pos/load → CSV loader                      │
└──────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────┐
│  dashboard/index.html                        │
│  Vanilla JS, polling every 5s                │
│  KPIs · Funnel · Heatmap · Anomalies · Feed  │
└──────────────────────────────────────────────┘
```

---

## Stage 1: Detection Layer

### Why I process per-frame with class filtering
I set `classes=[0]` (COCO person class) from the start. Without this, the model detects chairs, bags, and mannequins — all common in retail — and each becomes a phantom visitor. This single filter cut false positives dramatically in my test runs on sample footage.

### Tracking: why I separate detection from tracking
Detection alone gives me bounding boxes per frame with no identity. ByteTrack adds identity continuity using IoU-based matching with a Kalman filter prediction for where each box will be next frame. This handles the most common retail scenario: a person momentarily occluded by a display shelf reappears a few frames later as the same visitor, not a new ENTRY.

I chose ByteTrack's `track_buffer=30` (1 second at 30fps). This was a deliberate tuning choice — too short and brief occlusions create phantom visitors; too long and a genuine new visitor who arrives in the same location as someone who just left gets merged. 1 second felt right for retail aisle widths based on the clip specs.

### Staff detection: why HSV torso analysis
I evaluated three approaches:
1. **Per-person bounding box sent to a VLM** — accurate but 1-3 second API latency per new track makes it unusable at 15fps
2. **Fine-tuned binary classifier** — best accuracy but requires labelled training data I don't have
3. **HSV torso colour heuristic** — works because retail staff wear consistent dark solid uniforms; low saturation + low brightness in the torso region is a strong signal

I went with option 3, with awareness of its failure mode: customers wearing dark clothing get flagged. This means the `is_staff` flag is conservative — I never falsely exclude a real customer, I occasionally keep a staff member in the customer count. That's the safer error direction for a conversion rate metric.

### Re-entry: the hardest edge case
The problem says "re-entry inflation is a known vendor problem." My approach: when a new track appears, I check all recently-exited tracks (within 300 frames = 10 seconds) and compare bounding-box IoU. If IoU > 0.3 with a recently-exited visitor, I treat it as a REENTRY event (same visitor_id, new session_seq) rather than a fresh ENTRY. 

This catches walk-in/walk-out/walk-back patterns. It doesn't catch someone who left 5 minutes ago and returned — at that point the exit window has expired and they get a fresh ENTRY. I consider this correct business logic: a 5-minute absence is semantically a new visit.

### Group entry handling
ByteTrack assigns independent track IDs to overlapping bounding boxes at detection time. If 3 people enter simultaneously, YOLO produces 3 separate bounding boxes (with slightly different confidences and positions), and ByteTrack assigns each a unique track_id. Each track → one ENTRY event with a distinct visitor_id. I verified this with a synthetic test case in `tests/test_pipeline.py::test_group_entry_produces_individual_events`.

### Empty store periods
Active tracks dictionary is empty → no detections → no events. The API returns zeros, not nulls. I added a specific test for this (`test_zero_traffic_store`) because an API that returns `null` for conversion_rate breaks any dashboard that tries to format it as a percentage.

---

## Stage 2: Event Schema

The event schema is the interface between two independently runnable systems (pipeline and API). I designed it so that:
- All analytics queries can be answered from flat SQL columns (no JSONB parsing in hot paths)
- The `metadata` sub-object holds contextual fields that are only populated for specific event types
- `confidence` is always present and never clamped — low confidence is information, not noise

One decision I made deliberately: `BILLING_QUEUE_ABANDON` is only emittable with POS correlation. The pipeline emits it when a visitor leaves the BILLING zone and no POS transaction follows within 5 minutes. This requires the pipeline to either run post-hoc (after the clip ends) or maintain a pending-abandon buffer. I implemented the post-hoc path since the problem provides clips rather than a live stream.

---

## Stage 3: Intelligence API

### Why visitor_sessions is a live-updated table, not a view
A PostgreSQL VIEW recalculates on every query. A MATERIALIZED VIEW has a refresh lag. Since the problem says "real-time — not cached from yesterday," I maintain `visitor_sessions` as a regular table, updated on every event ingest. The write cost per event is one additional upsert. The read cost for funnel/metrics queries goes from O(n events) to O(sessions), which is 1-2 orders of magnitude smaller for a store that's been open 8 hours.

### POS correlation design
The spec says "visitor in billing zone in the 5-minute window before a transaction timestamp counts as converted." I run this as a separate step (`POST /pos/correlate/{store_id}`) triggered after events are loaded. This separation means:
1. Event ingest is fast (no POS join on every event)
2. Correlation can be re-run if the POS CSV is updated
3. The conversion rate is conservative — only billing-zone visitors within the time window get credit

### Anomaly detection: threshold choices
- **Queue spike**: fires when current queue > 2× 7-day average. The 2× multiplier came from thinking about what an on-call engineer actually needs to act on — a queue of 3 when average is 2 is noise; a queue of 8 when average is 3 is a real problem.
- **Conversion drop**: fires when today's rate is below 70% of 7-day average. I chose 70% not 80% because day-to-day natural variation in retail is significant (weekdays vs weekends). 70% filters out noise while catching real drops.
- **Dead zone**: 30-minute silence during active store hours. Only fires if the store has had ≥3 recent entries — avoids false alarms during opening/closing.
- **Stale feed**: 10-minute camera silence. This is the on-call engineer's first check and needs to be accurate — false positives burn trust.

### Structured logging
Every request logs: `trace_id`, `store_id`, `endpoint`, `latency_ms`, `event_count` (for ingest), `status_code`. The trace_id flows through response headers (`X-Trace-Id`) enabling correlation across logs without a full tracing infrastructure. This was the minimum viable observability that makes an on-call engineer's life survivable.

---

## Stage 4: Dashboard

Single HTML file, no build toolchain, served by nginx. The decision to avoid React/Vue was pragmatic: `docker compose up` must work on a clean machine with zero npm dependencies. The dashboard auto-polls every 5 seconds using `fetch()`. For Part E (live mode), events appear in the stream panel as they are processed by the pipeline.

---

## AI-Assisted Decisions

### 1. ByteTrack track_buffer tuning — AI helped, I overrode
I asked Claude to suggest a track_buffer value. It suggested 50 frames (1.67 seconds). I tested this on the sample footage and found it was merging genuinely different visitors in the billing queue area where multiple people stand close together. I reduced to 30 (1 second) which gave better separation. The AI's suggestion was a reasonable starting point but needed empirical adjustment.

### 2. Session materialisation strategy — AI suggested view, I used table
The AI suggested a PostgreSQL materialized view refreshed every 30 seconds. I changed this to a live-updated regular table because the 30-second lag would mean the `/metrics` endpoint shows yesterday's conversion rate to a manager checking their phone during the lunch rush. The AI missed the real-time requirement. I caught it because I kept asking "what does this look like at 2pm on a busy Saturday?"

### 3. POS correlation window — AI proposed 10 minutes, I used 5
The AI suggested a 10-minute window arguing "checkout queues can be long." I checked the sample clips: typical checkout in the billing footage was 2-4 minutes including waiting. A 10-minute window creates false positives — a visitor who browsed and left gets credited for a purchase made by a different person 9 minutes later. 5 minutes is conservative and accurate. I'd rather undercount conversion than overcount it — inflated metrics are worse than depressed ones for business decisions.
