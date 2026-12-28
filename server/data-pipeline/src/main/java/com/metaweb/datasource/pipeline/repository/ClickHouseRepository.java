package com.metaweb.datasource.pipeline.repository;

import com.baomidou.mybatisplus.core.conditions.query.QueryWrapper;
import com.metaweb.datasource.pipeline.repository.entity.InventoryAnalytics;
import com.metaweb.datasource.pipeline.repository.entity.OrderAnalytics;
import com.metaweb.datasource.pipeline.repository.entity.UserBehaviorAnalytics;
import com.metaweb.datasource.pipeline.repository.mapper.InventoryAnalyticsMapper;
import com.metaweb.datasource.pipeline.repository.mapper.OrderAnalyticsMapper;
import com.metaweb.datasource.pipeline.repository.mapper.UserBehaviorAnalyticsMapper;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Repository;

@Slf4j
@Repository
public class ClickHouseRepository {

    @Autowired
    private OrderAnalyticsMapper orderAnalyticsMapper;

    @Autowired
    private InventoryAnalyticsMapper inventoryAnalyticsMapper;

    @Autowired
    private UserBehaviorAnalyticsMapper userBehaviorAnalyticsMapper;

    public void insertOrderAnalytics(OrderAnalytics analytics) {
        requireEventId(analytics.getEventId());
        if (orderAnalyticsMapper.selectCount(new QueryWrapper<OrderAnalytics>()
            .eq("event_id", analytics.getEventId())) > 0) {
            log.debug("Skipping duplicate order analytics event: {}", analytics.getEventId());
            return;
        }
        orderAnalyticsMapper.insert(analytics);
    }

    public void insertInventoryAnalytics(InventoryAnalytics analytics) {
        requireEventId(analytics.getEventId());
        if (inventoryAnalyticsMapper.selectCount(new QueryWrapper<InventoryAnalytics>()
            .eq("event_id", analytics.getEventId())) > 0) {
            log.debug("Skipping duplicate inventory analytics event: {}", analytics.getEventId());
            return;
        }
        inventoryAnalyticsMapper.insert(analytics);
    }

    public void insertUserBehaviorAnalytics(UserBehaviorAnalytics analytics) {
        requireEventId(analytics.getEventId());
        if (userBehaviorAnalyticsMapper.selectCount(new QueryWrapper<UserBehaviorAnalytics>()
            .eq("event_id", analytics.getEventId())) > 0) {
            log.debug("Skipping duplicate user behavior analytics event: {}", analytics.getEventId());
            return;
        }
        userBehaviorAnalyticsMapper.insert(analytics);
    }

    private void requireEventId(String eventId) {
        if (eventId == null || eventId.isBlank()) {
            throw new IllegalArgumentException("eventId is required for ClickHouse ingestion");
        }
    }
}
