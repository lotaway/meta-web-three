ALTER TABLE mes_scada_device_command
    ADD COLUMN IF NOT EXISTS publish_attempts INTEGER NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS last_publish_attempt_at TIMESTAMP,
    ADD COLUMN IF NOT EXISTS last_publish_error TEXT;
