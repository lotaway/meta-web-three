-- SCADA device commands (mes_scada_device_command)
CREATE TABLE IF NOT EXISTS mes_scada_device_command (
    id BIGINT PRIMARY KEY,
    command_code VARCHAR(64) NOT NULL,
    equipment_code VARCHAR(100) NOT NULL,
    command_type VARCHAR(32) NOT NULL,
    payload TEXT,
    status VARCHAR(16) NOT NULL DEFAULT 'PENDING',
    created_by VARCHAR(128),
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    executed_at TIMESTAMP,
    result_message TEXT,
    CONSTRAINT uk_scada_device_command_code UNIQUE (command_code)
);
CREATE INDEX IF NOT EXISTS idx_scada_device_command_equipment_time
    ON mes_scada_device_command (equipment_code, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_scada_device_command_status_time
    ON mes_scada_device_command (status, created_at);

