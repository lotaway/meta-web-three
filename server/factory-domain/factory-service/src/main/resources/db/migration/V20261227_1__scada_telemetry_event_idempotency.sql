ALTER TABLE mes_scada_telemetry ADD COLUMN IF NOT EXISTS event_id VARCHAR(128);

CREATE UNIQUE INDEX IF NOT EXISTS uk_scada_telemetry_event_id
    ON mes_scada_telemetry (event_id) WHERE event_id IS NOT NULL;
