CREATE TABLE IF NOT EXISTS mes_material_requirement (
    id BIGINT PRIMARY KEY,
    requirement_no VARCHAR(100) NOT NULL UNIQUE,
    work_order_no VARCHAR(100) NOT NULL UNIQUE,
    product_code VARCHAR(100) NOT NULL,
    product_name VARCHAR(255),
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    bom_version VARCHAR(100),
    bom_id BIGINT,
    bom_effective_at TIMESTAMP,
    status VARCHAR(32) NOT NULL DEFAULT 'DRAFT',
    warehouse_id VARCHAR(100),
    workshop_id VARCHAR(100),
    requirement_type VARCHAR(32) NOT NULL DEFAULT 'NORMAL',
    required_date TIMESTAMP,
    created_by VARCHAR(100),
    updated_by VARCHAR(100),
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT ck_mes_material_requirement_status
        CHECK (status IN ('DRAFT', 'CONFIRMED', 'ISSUED', 'PARTIALLY_ISSUED', 'COMPLETED', 'CANCELLED'))
);

CREATE INDEX IF NOT EXISTS idx_mes_material_requirement_status
    ON mes_material_requirement(status);

CREATE INDEX IF NOT EXISTS idx_mes_material_requirement_warehouse
    ON mes_material_requirement(warehouse_id);

CREATE INDEX IF NOT EXISTS idx_mes_material_requirement_workshop
    ON mes_material_requirement(workshop_id);

CREATE INDEX IF NOT EXISTS idx_mes_material_requirement_product
    ON mes_material_requirement(product_code);

CREATE TABLE IF NOT EXISTS mes_material_requirement_item (
    id BIGINT PRIMARY KEY,
    requirement_id BIGINT NOT NULL REFERENCES mes_material_requirement(id) ON DELETE CASCADE,
    material_code VARCHAR(100) NOT NULL,
    material_name VARCHAR(255),
    material_spec VARCHAR(255),
    unit_code VARCHAR(64) NOT NULL,
    unit_name VARCHAR(100),
    required_quantity DOUBLE PRECISION NOT NULL CHECK (required_quantity > 0),
    issued_quantity DOUBLE PRECISION NOT NULL DEFAULT 0 CHECK (issued_quantity >= 0),
    pending_quantity DOUBLE PRECISION NOT NULL CHECK (pending_quantity >= 0),
    scrap_quantity DOUBLE PRECISION NOT NULL DEFAULT 0 CHECK (scrap_quantity >= 0),
    location_id VARCHAR(100),
    batch_no VARCHAR(100),
    status VARCHAR(32) NOT NULL DEFAULT 'PENDING',
    remark TEXT,
    required_date TIMESTAMP,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT uq_mes_material_requirement_item UNIQUE (requirement_id, material_code),
    CONSTRAINT ck_mes_material_requirement_item_scrap CHECK (scrap_quantity <= issued_quantity),
    CONSTRAINT ck_mes_material_requirement_item_status
        CHECK (status IN ('PENDING', 'ISSUED', 'PARTIALLY_ISSUED'))
);

CREATE INDEX IF NOT EXISTS idx_mes_material_requirement_item_requirement
    ON mes_material_requirement_item(requirement_id);

CREATE INDEX IF NOT EXISTS idx_mes_material_requirement_item_material
    ON mes_material_requirement_item(material_code);
