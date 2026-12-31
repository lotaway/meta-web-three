CREATE TABLE IF NOT EXISTS tb_share_reward_config (
    id BIGINT PRIMARY KEY,
    config_name VARCHAR(128) NOT NULL,
    reward_type INT NOT NULL,
    fixed_amount NUMERIC(18, 4),
    percentage NUMERIC(10, 4),
    max_reward_count INT,
    max_reward_amount NUMERIC(18, 4),
    status INT NOT NULL DEFAULT 0,
    valid_from TIMESTAMP,
    valid_to TIMESTAMP,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_share_reward_config_status ON tb_share_reward_config(status);

CREATE TABLE IF NOT EXISTS tb_share_record (
    id BIGINT PRIMARY KEY,
    sharer_id BIGINT NOT NULL,
    shared_item_id BIGINT NOT NULL,
    item_type VARCHAR(32) NOT NULL,
    share_channel VARCHAR(32),
    share_url VARCHAR(512) NOT NULL UNIQUE,
    click_count INT NOT NULL DEFAULT 0,
    purchase_count INT NOT NULL DEFAULT 0,
    reward_amount NUMERIC(18, 4) NOT NULL DEFAULT 0,
    status VARCHAR(32) NOT NULL DEFAULT 'ACTIVE',
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_share_record_sharer ON tb_share_record(sharer_id);
CREATE INDEX IF NOT EXISTS idx_share_record_item ON tb_share_record(shared_item_id, item_type);

CREATE TABLE IF NOT EXISTS tb_distribution_relation (
    id BIGINT PRIMARY KEY,
    user_id BIGINT NOT NULL UNIQUE,
    referrer_id BIGINT NOT NULL,
    level INT NOT NULL DEFAULT 1,
    root_referrer_id BIGINT NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'ACTIVE',
    bind_time TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_distribution_relation_referrer ON tb_distribution_relation(referrer_id);
CREATE INDEX IF NOT EXISTS idx_distribution_relation_root ON tb_distribution_relation(root_referrer_id);

CREATE TABLE IF NOT EXISTS tb_distribution_reward (
    id BIGINT PRIMARY KEY,
    referrer_id BIGINT NOT NULL,
    buyer_id BIGINT NOT NULL,
    order_id BIGINT NOT NULL,
    order_amount NUMERIC(18, 4) NOT NULL,
    commission_amount NUMERIC(18, 4) NOT NULL,
    level INT NOT NULL DEFAULT 1,
    status VARCHAR(32) NOT NULL DEFAULT 'PENDING',
    settled_time TIMESTAMP,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT uk_distribution_reward_order_buyer_referrer UNIQUE(order_id, buyer_id, referrer_id)
);

CREATE INDEX IF NOT EXISTS idx_distribution_reward_referrer ON tb_distribution_reward(referrer_id);
CREATE INDEX IF NOT EXISTS idx_distribution_reward_order ON tb_distribution_reward(order_id);
CREATE INDEX IF NOT EXISTS idx_distribution_reward_status ON tb_distribution_reward(status);

CREATE TABLE IF NOT EXISTS tb_community (
    id BIGINT PRIMARY KEY,
    community_name VARCHAR(128) NOT NULL,
    description TEXT,
    owner_id BIGINT NOT NULL,
    avatar_url VARCHAR(512),
    member_count INT NOT NULL DEFAULT 0,
    max_members INT NOT NULL DEFAULT 500,
    status VARCHAR(32) NOT NULL DEFAULT 'ACTIVE',
    invite_code VARCHAR(64) NOT NULL UNIQUE,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_community_owner ON tb_community(owner_id);
CREATE INDEX IF NOT EXISTS idx_community_status ON tb_community(status);

CREATE TABLE IF NOT EXISTS tb_community_member (
    id BIGINT PRIMARY KEY,
    community_id BIGINT NOT NULL,
    user_id BIGINT NOT NULL,
    role VARCHAR(32) NOT NULL DEFAULT 'MEMBER',
    nickname VARCHAR(128),
    message_count INT NOT NULL DEFAULT 0,
    status VARCHAR(32) NOT NULL DEFAULT 'ACTIVE',
    joined_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    last_active_at TIMESTAMP,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT uk_community_member_user UNIQUE(community_id, user_id)
);

CREATE INDEX IF NOT EXISTS idx_community_member_user ON tb_community_member(user_id);
CREATE INDEX IF NOT EXISTS idx_community_member_role ON tb_community_member(role);

CREATE TABLE IF NOT EXISTS tb_share_reward_settlement (
    id BIGINT PRIMARY KEY,
    share_record_id BIGINT NOT NULL,
    order_id BIGINT NOT NULL,
    buyer_id BIGINT NOT NULL,
    sharer_id BIGINT NOT NULL,
    reward_amount NUMERIC(18, 4) NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT uk_share_reward_settlement_record_order UNIQUE(share_record_id, order_id)
);

CREATE INDEX IF NOT EXISTS idx_share_reward_settlement_order ON tb_share_reward_settlement(order_id);
CREATE INDEX IF NOT EXISTS idx_share_reward_settlement_sharer ON tb_share_reward_settlement(sharer_id);

CREATE TABLE IF NOT EXISTS tb_anchor (
    id BIGINT PRIMARY KEY,
    user_id BIGINT NOT NULL UNIQUE,
    anchor_name VARCHAR(128) NOT NULL,
    avatar VARCHAR(512),
    description TEXT,
    follower_count INT NOT NULL DEFAULT 0,
    status INT NOT NULL DEFAULT 0,
    create_time VARCHAR(64),
    update_time VARCHAR(64)
);

CREATE TABLE IF NOT EXISTS tb_live_room (
    id BIGINT PRIMARY KEY,
    anchor_id BIGINT NOT NULL,
    room_name VARCHAR(200) NOT NULL,
    cover_image VARCHAR(512),
    description TEXT,
    viewer_count INT NOT NULL DEFAULT 0,
    status INT NOT NULL DEFAULT 0,
    start_time VARCHAR(64),
    end_time VARCHAR(64),
    create_time VARCHAR(64),
    update_time VARCHAR(64)
);

CREATE INDEX IF NOT EXISTS idx_live_room_anchor ON tb_live_room(anchor_id);
CREATE INDEX IF NOT EXISTS idx_live_room_status ON tb_live_room(status);

CREATE TABLE IF NOT EXISTS tb_live_product (
    id BIGINT PRIMARY KEY,
    room_id BIGINT NOT NULL,
    product_id BIGINT NOT NULL,
    sku_id BIGINT NOT NULL,
    sku_code VARCHAR(128) NOT NULL,
    product_name VARCHAR(200) NOT NULL,
    product_image VARCHAR(512),
    price BIGINT NOT NULL,
    discount_price BIGINT NOT NULL,
    stock INT NOT NULL DEFAULT 0,
    status INT NOT NULL DEFAULT 0,
    create_time VARCHAR(64),
    update_time VARCHAR(64)
);

ALTER TABLE tb_live_product ADD COLUMN IF NOT EXISTS sku_id BIGINT;
ALTER TABLE tb_live_product ADD COLUMN IF NOT EXISTS sku_code VARCHAR(128);

CREATE INDEX IF NOT EXISTS idx_live_product_room ON tb_live_product(room_id);
CREATE INDEX IF NOT EXISTS idx_live_product_product ON tb_live_product(product_id);

CREATE TABLE IF NOT EXISTS tb_live_order (
    id BIGINT PRIMARY KEY,
    room_id BIGINT NOT NULL,
    product_id BIGINT NOT NULL,
    live_product_id BIGINT NOT NULL,
    user_id BIGINT NOT NULL,
    order_id BIGINT NOT NULL UNIQUE,
    shipping_address_id BIGINT NOT NULL,
    request_id VARCHAR(128) NOT NULL,
    quantity INT NOT NULL,
    total_amount BIGINT NOT NULL,
    status INT NOT NULL DEFAULT 0,
    create_time VARCHAR(64),
    update_time VARCHAR(64)
);

CREATE INDEX IF NOT EXISTS idx_live_order_room ON tb_live_order(room_id);
ALTER TABLE tb_live_order ADD COLUMN IF NOT EXISTS live_product_id BIGINT;
ALTER TABLE tb_live_order ADD COLUMN IF NOT EXISTS shipping_address_id BIGINT;
ALTER TABLE tb_live_order ADD COLUMN IF NOT EXISTS request_id VARCHAR(128);
ALTER TABLE tb_live_order ADD COLUMN IF NOT EXISTS compensation_attempts INT NOT NULL DEFAULT 0;
ALTER TABLE tb_live_order ADD COLUMN IF NOT EXISTS compensation_last_error TEXT;

CREATE UNIQUE INDEX IF NOT EXISTS uk_live_order_user_request
    ON tb_live_order(user_id, request_id);

CREATE INDEX IF NOT EXISTS idx_live_order_status ON tb_live_order(status, id);
CREATE INDEX IF NOT EXISTS idx_live_order_user ON tb_live_order(user_id);

CREATE TABLE IF NOT EXISTS tb_live_comment (
    id BIGINT PRIMARY KEY,
    room_id BIGINT NOT NULL,
    user_id BIGINT NOT NULL,
    user_name VARCHAR(128) NOT NULL,
    content TEXT NOT NULL,
    type INT NOT NULL DEFAULT 0,
    create_time VARCHAR(64)
);

CREATE INDEX IF NOT EXISTS idx_live_comment_room ON tb_live_comment(room_id);
CREATE INDEX IF NOT EXISTS idx_live_comment_user ON tb_live_comment(user_id);

CREATE TABLE IF NOT EXISTS tb_group_buy_activity (
    id BIGINT PRIMARY KEY,
    activity_name VARCHAR(200) NOT NULL,
    product_id BIGINT NOT NULL,
    sku_id BIGINT NOT NULL,
    sku_code VARCHAR(128) NOT NULL,
    product_name VARCHAR(255) NOT NULL,
    single_price NUMERIC(18, 2) NOT NULL,
    group_price NUMERIC(18, 2) NOT NULL,
    required_quantity INT NOT NULL,
    current_quantity INT NOT NULL DEFAULT 0,
    status INT NOT NULL DEFAULT 0,
    start_time TIMESTAMP,
    end_time TIMESTAMP,
    validity_hours INT NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_group_buy_activity_status_time
    ON tb_group_buy_activity(status, start_time, end_time);

CREATE TABLE IF NOT EXISTS tb_group_buy_team (
    id BIGINT PRIMARY KEY,
    activity_id BIGINT NOT NULL,
    team_no VARCHAR(64) NOT NULL UNIQUE,
    leader_id BIGINT NOT NULL,
    request_id VARCHAR(128) NOT NULL,
    request_hash VARCHAR(64) NOT NULL,
    required_quantity INT NOT NULL,
    current_quantity INT NOT NULL DEFAULT 0,
    status VARCHAR(32) NOT NULL,
    order_id BIGINT,
    expire_time TIMESTAMP,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT uk_group_buy_team_request UNIQUE(activity_id, leader_id, request_id)
);

CREATE INDEX IF NOT EXISTS idx_group_buy_team_activity ON tb_group_buy_team(activity_id);
CREATE INDEX IF NOT EXISTS idx_group_buy_team_status_expire ON tb_group_buy_team(status, expire_time);

CREATE TABLE IF NOT EXISTS tb_group_buy_order (
    id BIGINT PRIMARY KEY,
    team_id BIGINT NOT NULL,
    activity_id BIGINT NOT NULL,
    user_id BIGINT NOT NULL,
    order_no VARCHAR(64) NOT NULL UNIQUE,
    order_id BIGINT NOT NULL UNIQUE,
    request_id VARCHAR(128) NOT NULL,
    request_hash VARCHAR(64) NOT NULL,
    product_id BIGINT NOT NULL,
    sku_id BIGINT NOT NULL,
    quantity INT NOT NULL,
    unit_price NUMERIC(18, 2) NOT NULL,
    total_amount NUMERIC(18, 2) NOT NULL,
    status VARCHAR(32) NOT NULL,
    is_leader BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT uk_group_buy_order_team_user UNIQUE(team_id, user_id)
);

CREATE INDEX IF NOT EXISTS idx_group_buy_order_activity ON tb_group_buy_order(activity_id);
CREATE INDEX IF NOT EXISTS idx_group_buy_order_user ON tb_group_buy_order(user_id);

ALTER TABLE tb_group_buy_team ADD COLUMN IF NOT EXISTS request_hash VARCHAR(64);
ALTER TABLE tb_group_buy_team ADD COLUMN IF NOT EXISTS compensation_attempts INT NOT NULL DEFAULT 0;
ALTER TABLE tb_group_buy_team ADD COLUMN IF NOT EXISTS compensation_last_error TEXT;
ALTER TABLE tb_group_buy_order ADD COLUMN IF NOT EXISTS request_hash VARCHAR(64);
