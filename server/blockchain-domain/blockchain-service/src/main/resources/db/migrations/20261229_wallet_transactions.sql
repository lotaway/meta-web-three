CREATE TABLE IF NOT EXISTS tb_wallet_transaction (
    id BIGSERIAL PRIMARY KEY,
    wallet_id BIGINT NOT NULL REFERENCES tb_wallet(id),
    user_id VARCHAR(64) NOT NULL,
    operator_id VARCHAR(64) NOT NULL,
    type VARCHAR(32) NOT NULL,
    amount DECIMAL(38, 8) NOT NULL CHECK (amount > 0),
    balance_before DECIMAL(38, 8) NOT NULL,
    balance_after DECIMAL(38, 8) NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_wallet_transaction_wallet_created
    ON tb_wallet_transaction (wallet_id, created_at DESC, id DESC);

CREATE INDEX IF NOT EXISTS idx_wallet_transaction_user_created
    ON tb_wallet_transaction (user_id, created_at DESC, id DESC);
