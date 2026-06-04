-- Store Intelligence Schema
-- Optimised for real-time metric queries

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Raw events table (append-only, partitioned by day)
CREATE TABLE IF NOT EXISTS events (
    event_id        UUID PRIMARY KEY,
    store_id        TEXT NOT NULL,
    camera_id       TEXT NOT NULL,
    visitor_id      TEXT NOT NULL,
    event_type      TEXT NOT NULL,
    timestamp       TIMESTAMPTZ NOT NULL,
    zone_id         TEXT,
    dwell_ms        INTEGER NOT NULL DEFAULT 0,
    is_staff        BOOLEAN NOT NULL DEFAULT FALSE,
    confidence      REAL NOT NULL,
    queue_depth     INTEGER,
    sku_zone        TEXT,
    session_seq     INTEGER,
    ingested_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_events_store_ts     ON events(store_id, timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_events_visitor       ON events(visitor_id);
CREATE INDEX IF NOT EXISTS idx_events_type         ON events(event_type);
CREATE INDEX IF NOT EXISTS idx_events_store_type   ON events(store_id, event_type, timestamp DESC);

-- Visitor sessions (materialised from events)
CREATE TABLE IF NOT EXISTS visitor_sessions (
    session_id      TEXT PRIMARY KEY,   -- visitor_id + date
    store_id        TEXT NOT NULL,
    visitor_id      TEXT NOT NULL,
    entry_time      TIMESTAMPTZ,
    exit_time       TIMESTAMPTZ,
    is_staff        BOOLEAN NOT NULL DEFAULT FALSE,
    zones_visited   TEXT[] DEFAULT '{}',
    reached_billing BOOLEAN DEFAULT FALSE,
    converted       BOOLEAN DEFAULT FALSE,
    conversion_txn  TEXT,
    reentry_count   INTEGER DEFAULT 0,
    last_updated    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_sessions_store      ON visitor_sessions(store_id);
CREATE INDEX IF NOT EXISTS idx_sessions_entry      ON visitor_sessions(store_id, entry_time DESC);
CREATE INDEX IF NOT EXISTS idx_sessions_staff      ON visitor_sessions(store_id, is_staff);

-- POS transactions
CREATE TABLE IF NOT EXISTS pos_transactions (
    transaction_id  TEXT PRIMARY KEY,
    store_id        TEXT NOT NULL,
    timestamp       TIMESTAMPTZ NOT NULL,
    basket_value    NUMERIC(10,2) NOT NULL,
    matched_session TEXT REFERENCES visitor_sessions(session_id)
);

CREATE INDEX IF NOT EXISTS idx_pos_store_ts ON pos_transactions(store_id, timestamp DESC);

-- Anomaly log
CREATE TABLE IF NOT EXISTS anomalies (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    store_id        TEXT NOT NULL,
    anomaly_type    TEXT NOT NULL,
    severity        TEXT NOT NULL CHECK (severity IN ('INFO','WARN','CRITICAL')),
    detected_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    resolved_at     TIMESTAMPTZ,
    description     TEXT NOT NULL,
    suggested_action TEXT NOT NULL,
    metadata        JSONB
);

CREATE INDEX IF NOT EXISTS idx_anomalies_store ON anomalies(store_id, detected_at DESC);

-- Feed health tracking
CREATE TABLE IF NOT EXISTS feed_health (
    store_id        TEXT PRIMARY KEY,
    last_event_ts   TIMESTAMPTZ,
    events_today    INTEGER DEFAULT 0,
    last_updated    TIMESTAMPTZ DEFAULT NOW()
);
