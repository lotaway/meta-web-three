ALTER TABLE mes_work_order
    ADD COLUMN IF NOT EXISTS bom_id BIGINT,
    ADD COLUMN IF NOT EXISTS bom_version VARCHAR(100),
    ADD COLUMN IF NOT EXISTS bom_effective_at TIMESTAMP;

CREATE INDEX IF NOT EXISTS idx_mes_work_order_bom_snapshot
    ON mes_work_order(bom_id, bom_version);
