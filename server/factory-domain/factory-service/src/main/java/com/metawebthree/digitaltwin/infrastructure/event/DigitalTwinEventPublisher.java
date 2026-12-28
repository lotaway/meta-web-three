package com.metawebthree.digitaltwin.infrastructure.event;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.kafka.core.KafkaTemplate;
import org.springframework.kafka.support.SendResult;
import org.springframework.stereotype.Component;

import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.CompletableFuture;

@Component
public class DigitalTwinEventPublisher {

    private static final Logger logger = LoggerFactory.getLogger(DigitalTwinEventPublisher.class);
    
    private final KafkaTemplate<String, String> kafkaTemplate;
    private final ObjectMapper objectMapper;
    
    @Value("${digital-twin.kafka.topic-prefix:digital-twin}")
    private String topicPrefix = "digital-twin";

    @Autowired
    public DigitalTwinEventPublisher(KafkaTemplate<String, String> kafkaTemplate, ObjectMapper objectMapper) {
        this.kafkaTemplate = kafkaTemplate;
        this.objectMapper = objectMapper;
    }

    public DigitalTwinEventPublisher(KafkaTemplate<String, String> kafkaTemplate) {
        this(kafkaTemplate, new ObjectMapper());
    }

    private void publishToKafka(String topic, Map<String, Object> event) {
        String eventType = String.valueOf(event.get("eventType"));
        Map<String, Object> enriched = DigitalTwinEventPayload.of(DigitalTwinEventType.valueOf(eventType), event);
        sendToKafka(topic, eventType, enriched);
    }

    private void sendToKafka(String topic, String eventType, Map<String, Object> event) {
        try {
            String json = objectMapper.writeValueAsString(event);
            CompletableFuture<SendResult<String, String>> future = submit(topic, eventType, event, json);
            if (future != null) future.whenComplete((result, error) -> logSendResult(topic, eventType, event, result, error));
        } catch (JsonProcessingException error) {
            throw new IllegalStateException("Failed to serialize digital twin event: " + eventType, error);
        }
    }

    private CompletableFuture<SendResult<String, String>> submit(String topic, String eventType, Map<String, Object> event, String json) {
        try {
            return kafkaTemplate.send(topic, json);
        } catch (RuntimeException error) {
            logger.error("Failed to submit digital twin event: topic={}, eventType={}, eventId={}",
                topic, eventType, event.get("eventId"), error);
            return null;
        }
    }

    private void logSendResult(String topic, String eventType, Map<String, Object> event, SendResult<String, String> result, Throwable error) {
        if (error != null) {
            logger.error("Failed to send digital twin event: topic={}, eventType={}, eventId={}",
                topic, eventType, event.get("eventId"), error);
            return;
        }
        logger.info("Digital twin event sent: topic={}, partition={}, offset={}, eventId={}",
            topic, result.getRecordMetadata().partition(), result.getRecordMetadata().offset(), event.get("eventId"));
    }

    private void publishEvent(DigitalTwinEventType type, String topic, Map<String, Object> fields) {
        Map<String, Object> event = new HashMap<>(fields);
        event.put("eventType", type.name());
        publishToKafka(topicPrefix + topic, event);
    }

    public void publishDeviceRegistered(Map<String, Object> fields) {
        publishEvent(DigitalTwinEventType.DEVICE_REGISTERED, ".device.registered", fields);
    }

    public void publishDeviceStatusChanged(Map<String, Object> fields) {
        publishEvent(DigitalTwinEventType.DEVICE_STATUS_CHANGED, ".device.status.changed", fields);
    }

    public void publishDeviceStatusChanged(String deviceCode, String status) {
        publishDeviceStatusChanged(Map.of("deviceCode", deviceCode, "status", status));
    }

    public void publishDevicePositionUpdated(String deviceCode, Double x, Double y, Double z, Double rotation) {
        Map<String, Object> fields = new HashMap<>();
        fields.put("deviceCode", deviceCode);
        Map<String, Object> position = new HashMap<>();
        position.put("x", x);
        position.put("y", y);
        position.put("z", z);
        fields.put("position", position);
        fields.put("rotation", rotation);
        publishEvent(DigitalTwinEventType.DEVICE_POSITION_UPDATED, ".device.position.updated", fields);
    }

    public void publishWorkshopCreated(Map<String, Object> fields) {
        publishEvent(DigitalTwinEventType.WORKSHOP_CREATED, ".workshop.created", fields);
    }

    public void publishProductionLineCreated(Map<String, Object> fields) {
        publishEvent(DigitalTwinEventType.PRODUCTION_LINE_CREATED, ".production.line.created", fields);
    }

    public void publishProductionOutputUpdated(Map<String, Object> fields) {
        Map<String, Object> event = new HashMap<>(fields);
        event.put("eventType", DigitalTwinEventType.PRODUCTION_OUTPUT_UPDATED.name());
        logger.info("Publishing PRODUCTION_OUTPUT_UPDATED: line={}, output={}", fields.get("lineCode"), fields.get("output"));
        publishToKafka(topicPrefix + ".production.output.updated", event);
    }

    public void publishAlertCreated(Map<String, Object> fields) {
        Map<String, Object> event = new HashMap<>(fields);
        event.put("eventType", DigitalTwinEventType.ALERT_CREATED.name());
        logger.info("Publishing ALERT_CREATED: {} [{}]", fields.get("alertCode"), fields.get("level"));
        publishToKafka(topicPrefix + ".alert.created", event);
    }

    public void publishAlertAcknowledged(Map<String, Object> fields) {
        publishEvent(DigitalTwinEventType.ALERT_ACKNOWLEDGED, ".alert.acknowledged", fields);
    }

    public void publishAlertResolved(Map<String, Object> fields) {
        publishEvent(DigitalTwinEventType.ALERT_RESOLVED, ".alert.resolved", fields);
    }

    public void publishDeviceRegistered(String deviceCode) {
        publishDeviceRegistered(Map.of("deviceCode", deviceCode));
    }

    public void publishDevicePositionUpdated(String deviceCode, Double x, Double y, Double z) {
        publishDevicePositionUpdated(deviceCode, x, y, z, null);
    }

    public void publishWorkshopCreated(String workshopCode) {
        publishWorkshopCreated(Map.of("workshopCode", workshopCode));
    }

    public void publishProductionLineCreated(String lineCode) {
        publishProductionLineCreated(Map.of("lineCode", lineCode));
    }

    public void publishAlertAcknowledged(Long alertId) {
        publishAlertAcknowledged(Map.of("alertId", alertId));
    }

    public void publishAlertResolved(Long alertId) {
        publishAlertResolved(Map.of("alertId", alertId));
    }

    public void publishWarehouseStatusChanged(String warehouseCode, String status) {
        Map<String, Object> event = new HashMap<>();
        event.put("eventType", DigitalTwinEventType.WAREHOUSE_STATUS_CHANGED.name());
        event.put("warehouseCode", warehouseCode);
        event.put("status", status);
        event.put("timestamp", System.currentTimeMillis());
        logger.info("Publishing WAREHOUSE_STATUS_CHANGED: {} -> {}", warehouseCode, status);
        publishToKafka(topicPrefix + ".warehouse.status.changed", event);
    }

    public void publishInventoryLevelChanged(String warehouseCode, String sku, Integer quantity, String status) {
        Map<String, Object> event = new HashMap<>();
        event.put("eventType", DigitalTwinEventType.INVENTORY_LEVEL_CHANGED.name());
        event.put("warehouseCode", warehouseCode);
        event.put("sku", sku);
        event.put("quantity", quantity);
        event.put("status", status);
        event.put("timestamp", System.currentTimeMillis());
        logger.info("Publishing INVENTORY_LEVEL_CHANGED: {} SKU={} qty={}", warehouseCode, sku, quantity);
        publishToKafka(topicPrefix + ".inventory.level.changed", event);
    }

    public void publishInventoryAlertCreated(String warehouseCode, String alertCode, String level, String message) {
        Map<String, Object> event = new HashMap<>();
        event.put("eventType", DigitalTwinEventType.INVENTORY_ALERT_CREATED.name());
        event.put("warehouseCode", warehouseCode);
        event.put("alertCode", alertCode);
        event.put("level", level);
        event.put("message", message);
        event.put("timestamp", System.currentTimeMillis());
        logger.info("Publishing INVENTORY_ALERT_CREATED: {} [{}]", alertCode, level);
        publishToKafka(topicPrefix + ".inventory.alert.created", event);
    }

    public void publishRestockSuggestionCreated(String warehouseCode, String sku, Integer suggestedQty, String reason) {
        Map<String, Object> event = new HashMap<>();
        event.put("eventType", DigitalTwinEventType.RESTOCK_SUGGESTION_CREATED.name());
        event.put("warehouseCode", warehouseCode);
        event.put("sku", sku);
        event.put("suggestedQty", suggestedQty);
        event.put("reason", reason);
        event.put("timestamp", System.currentTimeMillis());
        logger.info("Publishing RESTOCK_SUGGESTION_CREATED: SKU={} qty={}", sku, suggestedQty);
        publishToKafka(topicPrefix + ".restock.suggestion.created", event);
    }

    public void publishShelfStatusChanged(String warehouseCode, String shelfCode, String status) {
        Map<String, Object> event = new HashMap<>();
        event.put("eventType", DigitalTwinEventType.SHELF_STATUS_CHANGED.name());
        event.put("warehouseCode", warehouseCode);
        event.put("shelfCode", shelfCode);
        event.put("status", status);
        event.put("timestamp", System.currentTimeMillis());
        logger.info("Publishing SHELF_STATUS_CHANGED: {} shelf={}", warehouseCode, shelfCode);
        publishToKafka(topicPrefix + ".shelf.status.changed", event);
    }
}