ALTER TABLE cash_flow_forecast ADD COLUMN IF NOT EXISTS version_group_id VARCHAR(64);
ALTER TABLE cash_flow_forecast ADD COLUMN IF NOT EXISTS version_number INTEGER NOT NULL DEFAULT 1;
ALTER TABLE cash_flow_forecast ADD COLUMN IF NOT EXISTS previous_version_id BIGINT REFERENCES cash_flow_forecast(id);

UPDATE cash_flow_forecast
SET version_group_id = forecast_no
WHERE version_group_id IS NULL;

ALTER TABLE cash_flow_forecast ALTER COLUMN version_group_id SET NOT NULL;

CREATE INDEX IF NOT EXISTS idx_cash_flow_forecast_version
ON cash_flow_forecast (version_group_id, version_number DESC);

CREATE UNIQUE INDEX IF NOT EXISTS uk_cash_flow_forecast_version
ON cash_flow_forecast (version_group_id, version_number);
