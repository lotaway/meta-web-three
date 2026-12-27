package com.metawebthree.digitaltwin.kafka;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.digitaltwin.application.ai.WarehouseAIService;
import com.metawebthree.digitaltwin.interfaces.websocket.DigitalTwinWebSocketHandler;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.kafka.annotation.DltHandler;
import org.springframework.kafka.annotation.KafkaListener;
import org.springframework.kafka.annotation.RetryableTopic;
import org.springframework.kafka.retrytopic.DltStrategy;
import org.springframework.retry.annotation.Backoff;
import org.springframework.kafka.support.KafkaHeaders;
import org.springframework.messaging.handler.annotation.Header;
import org.springframework.messaging.handler.annotation.Payload;
import org.springframework.stereotype.Component;

import java.nio.charset.StandardCharsets;
import java.util.Map;
import java.util.UUID;

@Component
public class DigitalTwinKafkaConsumer {

    private static final Logger logger = LoggerFactory.getLogger(DigitalTwinKafkaConsumer.class);
    private static final int DEFAULT_ANOMALY_DETECTION_HOURS = 24;
    private static final double DEFAULT_CONFIDENCE = 0.0;

    private final DigitalTwinWebSocketHandler webSocketHandler;
    private final WarehouseAIService aiService;
    private final ObjectMapper objectMapper = new ObjectMapper();

    public DigitalTwinKafkaConsumer(
            DigitalTwinWebSocketHandler webSocketHandler,
            WarehouseAIService aiService) {
        this.webSocketHandler = webSocketHandler;
        this.aiService = aiService;
    }

    @RetryableTopic(
        attempts = "3",
        backoff = @Backoff(delay = 1000, multiplier = 2.0),
        dltStrategy = DltStrategy.FAIL_ON_ERROR,
        include = {Exception.class}
    )
    @KafkaListener(topics = {"device.status.changed", "${digital-twin.kafka.topic-prefix:digital-twin}.device.status.changed"}, groupId = "digital-twin")
    public void consumeDeviceStatusChanged(String message) {
        processMessage("device.status.changed", message);
    }

    @RetryableTopic(attempts = "3", backoff = @Backoff(delay = 1000, multiplier = 2.0), dltStrategy = DltStrategy.FAIL_ON_ERROR)
    @KafkaListener(topics = {"device.registered", "${digital-twin.kafka.topic-prefix:digital-twin}.device.registered"}, groupId = "digital-twin")
    public void consumeDeviceRegistered(String message) {
        processMessage("device.registered", message);
    }

    @RetryableTopic(attempts = "3", backoff = @Backoff(delay = 1000, multiplier = 2.0), dltStrategy = DltStrategy.FAIL_ON_ERROR)
    @KafkaListener(topics = {"workshop.created", "${digital-twin.kafka.topic-prefix:digital-twin}.workshop.created"}, groupId = "digital-twin")
    public void consumeWorkshopCreated(String message) {
        processMessage("workshop.created", message);
    }

    @RetryableTopic(attempts = "3", backoff = @Backoff(delay = 1000, multiplier = 2.0), dltStrategy = DltStrategy.FAIL_ON_ERROR)
    @KafkaListener(topics = {"production.line.created", "${digital-twin.kafka.topic-prefix:digital-twin}.production.line.created"}, groupId = "digital-twin")
    public void consumeProductionLineCreated(String message) {
        processMessage("production.line.created", message);
    }

    @RetryableTopic(attempts = "3", backoff = @Backoff(delay = 1000, multiplier = 2.0), dltStrategy = DltStrategy.FAIL_ON_ERROR)
    @KafkaListener(topics = {"alert.acknowledged", "${digital-twin.kafka.topic-prefix:digital-twin}.alert.acknowledged"}, groupId = "digital-twin")
    public void consumeAlertAcknowledged(String message) {
        processMessage("alert.acknowledged", message);
    }

    @RetryableTopic(attempts = "3", backoff = @Backoff(delay = 1000, multiplier = 2.0), dltStrategy = DltStrategy.FAIL_ON_ERROR)
    @KafkaListener(topics = {"alert.resolved", "${digital-twin.kafka.topic-prefix:digital-twin}.alert.resolved"}, groupId = "digital-twin")
    public void consumeAlertResolved(String message) {
        processMessage("alert.resolved", message);
    }

    @RetryableTopic(
        attempts = "3",
        backoff = @Backoff(delay = 1000, multiplier = 2.0),
        dltStrategy = DltStrategy.FAIL_ON_ERROR
    )
    @KafkaListener(topics = {"device.position.updated", "${digital-twin.kafka.topic-prefix:digital-twin}.device.position.updated"}, groupId = "digital-twin")
    public void consumeDevicePositionUpdated(String message) {
        processMessage("device.position.updated", message);
    }

    @RetryableTopic(
        attempts = "3",
        backoff = @Backoff(delay = 1000, multiplier = 2.0),
        dltStrategy = DltStrategy.FAIL_ON_ERROR
    )
    @KafkaListener(topics = {"device.heartbeat", "${digital-twin.kafka.topic-prefix:digital-twin}.device.heartbeat"}, groupId = "digital-twin")
    public void consumeDeviceHeartbeat(String message) {
        processMessage("device.heartbeat", message);
    }

    @RetryableTopic(
        attempts = "3",
        backoff = @Backoff(delay = 1000, multiplier = 2.0),
        dltStrategy = DltStrategy.FAIL_ON_ERROR
    )
    @KafkaListener(topics = {"alert.created", "${digital-twin.kafka.topic-prefix:digital-twin}.alert.created"}, groupId = "digital-twin")
    public void consumeAlertCreated(String message) {
        processMessage("alert.created", message);
    }

    @RetryableTopic(
        attempts = "3",
        backoff = @Backoff(delay = 1000, multiplier = 2.0),
        dltStrategy = DltStrategy.FAIL_ON_ERROR
    )
    @KafkaListener(topics = {"production.output.updated", "${digital-twin.kafka.topic-prefix:digital-twin}.production.output.updated"}, groupId = "digital-twin")
    public void consumeProductionOutputUpdated(String message) {
        processMessage("production.output.updated", message);
    }

    @RetryableTopic(
        attempts = "3",
        backoff = @Backoff(delay = 1000, multiplier = 2.0),
        dltStrategy = DltStrategy.FAIL_ON_ERROR
    )
    @KafkaListener(topics = {"agv.position.updated", "${digital-twin.kafka.topic-prefix:digital-twin}.agv.position.updated"}, groupId = "digital-twin")
    public void consumeAgvPositionUpdated(String message) {
        processMessage("agv.position.updated", message);
    }

    @RetryableTopic(
        attempts = "3",
        backoff = @Backoff(delay = 1000, multiplier = 2.0),
        dltStrategy = DltStrategy.FAIL_ON_ERROR
    )
    @KafkaListener(topics = {"warehouse.status.changed", "${digital-twin.kafka.topic-prefix:digital-twin}.warehouse.status.changed"}, groupId = "digital-twin")
    public void consumeWarehouseStatusChanged(String message) {
        processMessage("warehouse.status.changed", message);
    }

    @RetryableTopic(
        attempts = "3",
        backoff = @Backoff(delay = 1000, multiplier = 2.0),
        dltStrategy = DltStrategy.FAIL_ON_ERROR
    )
    @KafkaListener(topics = {"inventory.level.changed", "${digital-twin.kafka.topic-prefix:digital-twin}.inventory.level.changed"}, groupId = "digital-twin")
    public void consumeInventoryLevelChanged(String message) {
        processMessage("inventory.level.changed", message);
    }

    @RetryableTopic(
        attempts = "3",
        backoff = @Backoff(delay = 1000, multiplier = 2.0),
        dltStrategy = DltStrategy.FAIL_ON_ERROR
    )
    @KafkaListener(topics = {"inventory.alert.created", "${digital-twin.kafka.topic-prefix:digital-twin}.inventory.alert.created"}, groupId = "digital-twin")
    public void consumeInventoryAlertCreated(String message) {
        processMessage("inventory.alert.created", message);
    }

    @RetryableTopic(
        attempts = "3",
        backoff = @Backoff(delay = 1000, multiplier = 2.0),
        dltStrategy = DltStrategy.FAIL_ON_ERROR
    )
    @KafkaListener(topics = {"restock.suggestion.created", "${digital-twin.kafka.topic-prefix:digital-twin}.restock.suggestion.created"}, groupId = "digital-twin")
    public void consumeRestockSuggestionCreated(String message) {
        processMessage("restock.suggestion.created", message);
    }

    @RetryableTopic(
        attempts = "3",
        backoff = @Backoff(delay = 1000, multiplier = 2.0),
        dltStrategy = DltStrategy.FAIL_ON_ERROR
    )
    @KafkaListener(topics = {"shelf.status.changed", "${digital-twin.kafka.topic-prefix:digital-twin}.shelf.status.changed"}, groupId = "digital-twin")
    public void consumeShelfStatusChanged(String message) {
        processMessage("shelf.status.changed", message);
    }

    @RetryableTopic(
        attempts = "3",
        backoff = @Backoff(delay = 1000, multiplier = 2.0),
        dltStrategy = DltStrategy.FAIL_ON_ERROR
    )
    @KafkaListener(topics = {"forecast.computed", "${digital-twin.kafka.topic-prefix:digital-twin}.forecast.computed"}, groupId = "digital-twin")
    public void consumeForecastComputed(String message) {
        processMessage("forecast.computed", message);
    }

    private void processMessage(String topic, String message) {
        JsonNode payload = parseJson(message);
        String logicalTopic = topic;
        String messageId = extractMessageId(payload, message);
        logger.debug("Received digital twin event: topic={}, eventId={}", logicalTopic, messageId);
        dispatchToHandler(logicalTopic, message);
    }

    private void broadcast(String eventType, String message) {
        JsonNode payload = parseJson(message);
        Map<String, Object> data = objectMapper.convertValue(payload, Map.class);
        String eventId = extractMessageId(payload, message);
        if (!data.containsKey("eventId") || data.get("eventId") == null || data.get("eventId").toString().isBlank()) {
            data.put("eventId", eventId);
        }
        data.putIfAbsent("eventType", eventType);
        data.putIfAbsent("timestamp", System.currentTimeMillis());
        webSocketHandler.broadcast(Map.of("type", eventType, "data", data));
    }

    private void dispatchToHandler(String topic, String message) {
        switch (topic) {
            case "device.registered" -> handleDeviceRegistered(message);
            case "device.status.changed" -> handleDeviceStatusChanged(message);
            case "workshop.created" -> handleWorkshopCreated(message);
            case "production.line.created" -> handleProductionLineCreated(message);
            case "device.position.updated" -> handleDevicePositionUpdated(message);
            case "device.heartbeat" -> handleDeviceHeartbeat(message);
            case "alert.created" -> handleAlertCreated(message);
            case "alert.acknowledged" -> handleAlertAcknowledged(message);
            case "alert.resolved" -> handleAlertResolved(message);
            case "production.output.updated" -> handleProductionOutputUpdated(message);
            case "agv.position.updated" -> handleAgvPositionUpdated(message);
            case "warehouse.status.changed" -> handleWarehouseStatusChanged(message);
            case "inventory.level.changed" -> handleInventoryLevelChanged(message);
            case "inventory.alert.created" -> handleInventoryAlertCreated(message);
            case "restock.suggestion.created" -> handleRestockSuggestionCreated(message);
            case "shelf.status.changed" -> handleShelfStatusChanged(message);
            case "forecast.computed" -> handleForecastComputed(message);
            default -> logger.warn("Unknown topic: {}", topic);
        }
    }

    private void handleDeviceRegistered(String message) {
        broadcast("DEVICE_REGISTERED", message);
    }

    private void handleDeviceStatusChanged(String message) {
        broadcast("DEVICE_STATUS_CHANGED", message);
    }

    private void handleWorkshopCreated(String message) {
        broadcast("WORKSHOP_CREATED", message);
    }

    private void handleProductionLineCreated(String message) {
        broadcast("PRODUCTION_LINE_CREATED", message);
    }

    private void handleDevicePositionUpdated(String message) {
        broadcast("DEVICE_POSITION_UPDATED", message);
    }

    private void handleDeviceHeartbeat(String message) {
        logger.debug("Device heartbeat received and ignored for digital twin");
    }

    private void handleAlertCreated(String message) {
        broadcast("ALERT_CREATED", message);
    }

    private void handleAlertAcknowledged(String message) {
        broadcast("ALERT_ACKNOWLEDGED", message);
    }

    private void handleAlertResolved(String message) {
        broadcast("ALERT_RESOLVED", message);
    }

    private void handleProductionOutputUpdated(String message) {
        broadcast("PRODUCTION_OUTPUT_UPDATED", message);
    }

    private void handleAgvPositionUpdated(String message) {
        broadcast("AGV_POSITION_UPDATED", message);
    }

    private void handleWarehouseStatusChanged(String message) {
        broadcast("WAREHOUSE_STATUS_CHANGED", message);
    }

    private void handleInventoryLevelChanged(String message) {
        broadcast("INVENTORY_LEVEL_CHANGED", message);
        detectAnomalyForInventory(message);
    }

    private void detectAnomalyForInventory(String message) {
        JsonNode node = parseJson(message);
        if (!node.has("sku") || !node.has("warehouseId") || node.get("sku").isNull()) return;
        invokeAndBroadcastAnomalies(node.get("sku").asText(), node.get("warehouseId").asLong());
    }

    private void invokeAndBroadcastAnomalies(String skuCode, Long warehouseId) {
        logger.info("Triggering AI anomaly detection for SKU {} in warehouse {}", skuCode, warehouseId);
        var anomalies = aiService.detectAnomalies(skuCode, warehouseId, DEFAULT_ANOMALY_DETECTION_HOURS);
        if (anomalies != null && !anomalies.isEmpty()) {
            logger.info("Detected {} anomalies for SKU {} in warehouse {}", 
                anomalies.size(), skuCode, warehouseId);
            webSocketHandler.broadcast(Map.of(
                "type", "ANOMALY_DETECTED",
                "data", Map.of(
                    "skuCode", skuCode,
                    "warehouseId", warehouseId,
                    "anomalies", anomalies
                )
            ));
        }
    }

    private void handleForecastComputed(String message) {
        JsonNode node = parseJson(message);
        String skuCode = node.has("skuCode") ? node.get("skuCode").asText() : null;
        Long warehouseId = node.has("warehouseId") ? node.get("warehouseId").asLong() : null;
        Integer predictedQty = node.has("predictedQuantity") ? node.get("predictedQuantity").asInt() : null;
        Double confidence = node.has("confidence") ? node.get("confidence").asDouble() : null;
        logger.info("Forecast computed for SKU {} in warehouse {}: predicted={}, confidence={}",
            skuCode, warehouseId, predictedQty, confidence);
        if (skuCode != null && warehouseId != null && predictedQty != null) {
            adjustSafetyStock(warehouseId, skuCode, predictedQty, confidence);
        }
        broadcast("FORECAST_COMPUTED", message);
    }

    private void adjustSafetyStock(Long warehouseId, String skuCode, Integer predictedQty, Double confidence) {
        logger.info("Adjusting safety stock for warehouse {} SKU {} based on forecast: predicted={}",
            warehouseId, skuCode, predictedQty);
        
        webSocketHandler.broadcast(Map.of(
            "type", "SAFETY_STOCK_ADJUSTED",
            "data", Map.of(
                "warehouseId", warehouseId,
                "skuCode", skuCode,
                "predictedQuantity", predictedQty,
                "confidence", confidence != null ? confidence : DEFAULT_CONFIDENCE,
                "adjustedAt", System.currentTimeMillis()
            )
        ));
    }

    private void handleInventoryAlertCreated(String message) {
        broadcast("INVENTORY_ALERT_CREATED", message);
    }

    private void handleRestockSuggestionCreated(String message) {
        broadcast("RESTOCK_SUGGESTION_CREATED", message);
    }

    private void handleShelfStatusChanged(String message) {
        broadcast("SHELF_STATUS_CHANGED", message);
    }

    private String extractMessageId(JsonNode node, String message) {
        for (String field : new String[]{"messageId", "id", "eventId"}) {
            String value = node.path(field).asText();
            if (!value.isBlank()) return value;
        }
        String deviceCode = node.path("deviceCode").asText();
        String timestamp = node.path("timestamp").asText();
        if (!deviceCode.isBlank() && !timestamp.isBlank()) return deviceCode + ":" + timestamp;
        return UUID.nameUUIDFromBytes(message.getBytes(StandardCharsets.UTF_8)).toString();
    }

    private JsonNode parseJson(String message) {
        try {
            JsonNode node = objectMapper.readTree(message);
            if (node == null || !node.isObject()) {
                throw new IllegalArgumentException("Kafka event payload must be a JSON object");
            }
            return node;
        } catch (Exception e) {
            if (e instanceof IllegalArgumentException invalid) throw invalid;
            throw new IllegalArgumentException("Invalid Kafka event payload", e);
        }
    }

    @DltHandler
    public void handleDlt(
            @Payload String message,
            @Header(KafkaHeaders.RECEIVED_TOPIC) String topic,
            @Header(value = KafkaHeaders.EXCEPTION_MESSAGE, required = false) String exceptionMessage) {
        String payloadHash = message == null ? "null" : Integer.toHexString(message.hashCode());
        int payloadLength = message == null ? 0 : message.length();
        logger.error("Kafka event exhausted retries and reached DLT: topic={}, error={}, payloadHash={}, payloadLength={}",
            topic, exceptionMessage, payloadHash, payloadLength);
    }
}