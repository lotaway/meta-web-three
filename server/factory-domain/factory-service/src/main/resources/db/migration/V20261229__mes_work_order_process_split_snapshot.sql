ALTER TABLE mes_work_order
    ADD COLUMN IF NOT EXISTS process_code VARCHAR(100),
    ADD COLUMN IF NOT EXISTS process_name VARCHAR(255),
    ADD COLUMN IF NOT EXISTS process_step_no INTEGER,
    ADD COLUMN IF NOT EXISTS process_step_count INTEGER,
    ADD COLUMN IF NOT EXISTS process_route_version INTEGER,
    ADD COLUMN IF NOT EXISTS process_workstation_id BIGINT,
    ADD COLUMN IF NOT EXISTS process_standard_time INTEGER,
    ADD COLUMN IF NOT EXISTS process_quality_checkpoint TEXT,
    ADD COLUMN IF NOT EXISTS process_predecessor_step_no INTEGER,
    ADD COLUMN IF NOT EXISTS process_successor_step_no INTEGER;

CREATE INDEX IF NOT EXISTS idx_mes_work_order_process_route_step
    ON mes_work_order (process_route_id, process_route_version, process_step_no)
    WHERE process_code IS NOT NULL;
