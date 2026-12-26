CREATE TABLE IF NOT EXISTS mes_scada_telemetry_failure (
    id BIGINT PRIMARY KEY,
    source_name VARCHAR(100) NOT NULL,
    topic VARCHAR(255) NOT NULL,
    payload TEXT,
    point_payload TEXT,
    failure_stage VARCHAR(32) NOT NULL,
    error_message VARCHAR(2000),
    status VARCHAR(16) NOT NULL DEFAULT 'OPEN',
    received_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    resolved_at TIMESTAMP,
    resolved_by VARCHAR(128),
    resolution_note TEXT
);
CREATE INDEX IF NOT EXISTS idx_scada_telemetry_failure_status_time
    ON mes_scada_telemetry_failure (status, received_at);
