package com.metaweb.datasource.pipeline.repository;

import com.metaweb.datasource.pipeline.repository.entity.InventoryAnalytics;
import com.metaweb.datasource.pipeline.repository.entity.OrderAnalytics;
import com.metaweb.datasource.pipeline.repository.entity.UserBehaviorAnalytics;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Repository;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;

@Slf4j
@Repository
public class ClickHouseRepository {

    private final JdbcTemplate clickHouseJdbcTemplate;

    public ClickHouseRepository(@Qualifier("clickHouseJdbcTemplate") JdbcTemplate clickHouseJdbcTemplate) {
        this.clickHouseJdbcTemplate = clickHouseJdbcTemplate;
    }

    public void insertOrderAnalytics(OrderAnalytics analytics) {
        requireEventId(analytics.getEventId());
        String sql = insertSql("order_analytics", "event_id,event_type,order_id,user_id,total_amount,status,event_time,product_info,payment_method,merchant_id,processed_time,year_month,day_of_week,hour_of_day", analytics.getEventId(), 14);
        clickHouseJdbcTemplate.update(sql,
                analytics.getEventId(), analytics.getEventType(), analytics.getOrderId(), analytics.getUserId(),
                analytics.getTotalAmount(), analytics.getStatus(), analytics.getEventTime(), analytics.getProductInfo(),
                analytics.getPaymentMethod(), analytics.getMerchantId(), analytics.getProcessedTime(),
                analytics.getYearMonth(), analytics.getDayOfWeek(), analytics.getHourOfDay());
    }

    public void insertInventoryAnalytics(InventoryAnalytics analytics) {
        requireEventId(analytics.getEventId());
        String sql = insertSql("inventory_analytics", "event_id,event_type,product_id,product_name,quantity,available_qty,reserved_qty,warehouse_id,event_time,operator,remark,processed_time", analytics.getEventId(), 12);
        clickHouseJdbcTemplate.update(sql,
                analytics.getEventId(), analytics.getEventType(), analytics.getProductId(), analytics.getProductName(),
                analytics.getQuantity(), analytics.getAvailableQty(), analytics.getReservedQty(), analytics.getWarehouseId(),
                analytics.getEventTime(), analytics.getOperator(), analytics.getRemark(), analytics.getProcessedTime());
    }

    public void insertUserBehaviorAnalytics(UserBehaviorAnalytics analytics) {
        requireEventId(analytics.getEventId());
        String sql = insertSql("user_behavior_analytics", "event_id,event_type,user_id,session_id,page_url,referrer,product_id,search_keyword,category,duration,device_type,browser,os,ip_address,event_time,extra_data,processed_time,browser_family", analytics.getEventId(), 18);
        clickHouseJdbcTemplate.update(sql,
                analytics.getEventId(), analytics.getEventType(), analytics.getUserId(), analytics.getSessionId(),
                analytics.getPageUrl(), analytics.getReferrer(), analytics.getProductId(), analytics.getSearchKeyword(),
                analytics.getCategory(), analytics.getDuration(), analytics.getDeviceType(), analytics.getBrowser(),
                analytics.getOs(), analytics.getIpAddress(), analytics.getEventTime(), analytics.getExtraData(),
                analytics.getProcessedTime(), analytics.getBrowserFamily());
    }

    public boolean orderEventExists(String eventId) {
        return containsEvent("order_analytics", eventId);
    }

    public boolean inventoryEventExists(String eventId) {
        return containsEvent("inventory_analytics", eventId);
    }

    public boolean userBehaviorEventExists(String eventId) {
        return containsEvent("user_behavior_analytics", eventId);
    }

    private boolean containsEvent(String table, String eventId) {
        return !clickHouseJdbcTemplate.queryForList(
                "SELECT 1 FROM meta_web_analytics." + table + " WHERE event_id = ? LIMIT 1",
                eventId).isEmpty();
    }

    private String insertSql(String table, String columns, String eventId, int valueCount) {
        String placeholders = String.join(",", java.util.Collections.nCopies(valueCount, "?"));
        return "INSERT INTO meta_web_analytics." + table + " (" + columns + ") "
                + "SETTINGS insert_deduplication_token = '" + deduplicationToken(table, eventId)
                + "', deduplicate_blocks_in_dependent_materialized_views = 1 "
                + "VALUES (" + placeholders + ")";
    }

    private String deduplicationToken(String table, String eventId) {
        try {
            byte[] digest = MessageDigest.getInstance("SHA-256")
                    .digest((table + ":" + eventId).getBytes(StandardCharsets.UTF_8));
            return HexFormat.of().formatHex(digest);
        } catch (NoSuchAlgorithmException error) {
            throw new IllegalStateException("SHA-256 is unavailable", error);
        }
    }

    private void requireEventId(String eventId) {
        if (eventId == null || eventId.isBlank()) {
            throw new IllegalArgumentException("eventId is required for ClickHouse ingestion");
        }
    }
}
