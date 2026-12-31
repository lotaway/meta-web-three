CREATE TABLE IF NOT EXISTS etl_event_ledger (
    sink_table VARCHAR(64) NOT NULL,
    event_id TEXT NOT NULL,
    payload_hash VARCHAR(64) NOT NULL,
    status VARCHAR(16) NOT NULL DEFAULT 'PENDING',
    attempt_count INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMPTZ,
    CONSTRAINT pk_etl_event_ledger PRIMARY KEY (sink_table, event_id),
    CONSTRAINT ck_etl_event_ledger_sink_table
        CHECK (sink_table IN ('order_analytics', 'inventory_analytics', 'user_behavior_analytics')),
    CONSTRAINT ck_etl_event_ledger_payload_hash
        CHECK (payload_hash ~ '^[0-9a-f]{64}        CHECK (status IN ('PENDING', 'COMPLETED'))
);

CREATE INDEX IF NOT EXISTS idx_etl_event_ledger_pending
    ON etl_event_ledger(updated_at)
    WHERE status = 'PENDING';
),
    CONSTRAINT ck_etl_event_ledger_status
        CHECK (status IN ('PENDING', 'COMPLETED'))
);

CREATE INDEX IF NOT EXISTS idx_etl_event_ledger_pending
    ON etl_event_ledger(updated_at)
    WHERE status = 'PENDING';
