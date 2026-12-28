ALTER TABLE meta_web_analytics.order_analytics
    ADD INDEX IF NOT EXISTS idx_order_event_id event_id TYPE bloom_filter(0.01) GRANULARITY 1;
ALTER TABLE meta_web_analytics.order_analytics MATERIALIZE INDEX idx_order_event_id;

ALTER TABLE meta_web_analytics.inventory_analytics
    ADD INDEX IF NOT EXISTS idx_inventory_event_id event_id TYPE bloom_filter(0.01) GRANULARITY 1;
ALTER TABLE meta_web_analytics.inventory_analytics MATERIALIZE INDEX idx_inventory_event_id;

ALTER TABLE meta_web_analytics.user_behavior_analytics
    ADD INDEX IF NOT EXISTS idx_user_behavior_event_id event_id TYPE bloom_filter(0.01) GRANULARITY 1;
ALTER TABLE meta_web_analytics.user_behavior_analytics MATERIALIZE INDEX idx_user_behavior_event_id;
