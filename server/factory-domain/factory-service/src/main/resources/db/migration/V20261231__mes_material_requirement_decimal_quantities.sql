ALTER TABLE mes_material_requirement_item
    ALTER COLUMN required_quantity TYPE NUMERIC USING required_quantity::NUMERIC,
    ALTER COLUMN issued_quantity TYPE NUMERIC USING issued_quantity::NUMERIC,
    ALTER COLUMN pending_quantity TYPE NUMERIC USING pending_quantity::NUMERIC,
    ALTER COLUMN scrap_quantity TYPE NUMERIC USING scrap_quantity::NUMERIC;
