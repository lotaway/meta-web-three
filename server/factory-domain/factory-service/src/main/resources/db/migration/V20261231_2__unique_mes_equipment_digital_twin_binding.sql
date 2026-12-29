DO $$
BEGIN
    IF EXISTS (
        SELECT digital_twin_device_code
        FROM mes_equipment
        WHERE digital_twin_device_code IS NOT NULL
        GROUP BY digital_twin_device_code
        HAVING COUNT(*) > 1
    ) THEN
        RAISE EXCEPTION 'Duplicate digital twin device bindings exist in mes_equipment';
    END IF;
END
$$;

CREATE UNIQUE INDEX IF NOT EXISTS uk_mes_equipment_digital_twin_device
    ON mes_equipment(digital_twin_device_code)
    WHERE digital_twin_device_code IS NOT NULL;
