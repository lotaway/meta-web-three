CREATE INDEX IF NOT EXISTS idx_outbox_event_aggregate_status_next
    ON tb_outbox_event(aggregate_type, status, next_attempt_at);
CREATE INDEX IF NOT EXISTS idx_outbox_event_aggregate_status_updated
    ON tb_outbox_event(aggregate_type, status, updated_at);
