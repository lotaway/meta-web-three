package com.metawebthree.production.infrastructure.event;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.event.EventType;
import com.metawebthree.production.domain.event.ProductionEventType;
import com.metawebthree.production.domain.entity.ProductionOrder;
import com.metawebthree.production.domain.entity.WorkStation;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.kafka.core.KafkaTemplate;
import org.springframework.stereotype.Component;

import java.time.Instant;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.UUID;

@Component
public class ProductionEventPublisher {
    private static final Logger logger = LoggerFactory.getLogger(ProductionEventPublisher.class);

    private final KafkaTemplate<String, String> kafkaTemplate;
    private final ObjectMapper objectMapper;

    public ProductionEventPublisher(KafkaTemplate<String, String> kafkaTemplate, ObjectMapper objectMapper) {
        this.kafkaTemplate = kafkaTemplate;
        this.objectMapper = objectMapper;
    }

    public void publishOrderCreated(ProductionOrder order) {
        publish(ProductionEventType.ORDER_CREATED.name(), order.getOrderCode(),
            payload("orderCode", order.getOrderCode(), "productCode", order.getProductCode(), "productName", order.getProductName(), "quantity", order.getQuantityPlanned(), "workshopCode", order.getWorkshopCode()));
    }

    public void publishOrderScheduled(ProductionOrder order) {
        publish(ProductionEventType.ORDER_SCHEDULED.name(), order.getOrderCode(),
            payload("orderCode", order.getOrderCode(), "line", order.getProductionLineCode()));
    }

    public void publishProductionStarted(ProductionOrder order) {
        publish(ProductionEventType.PRODUCTION_STARTED.name(), order.getOrderCode(), payload("orderCode", order.getOrderCode()));
    }

    public void publishProductionPaused(ProductionOrder order) {
        publish(ProductionEventType.PRODUCTION_PAUSED.name(), order.getOrderCode(), payload("orderCode", order.getOrderCode()));
    }

    public void publishProductionResumed(ProductionOrder order) {
        publish(ProductionEventType.PRODUCTION_RESUMED.name(), order.getOrderCode(), payload("orderCode", order.getOrderCode()));
    }

    public void publishProductionCompleted(ProductionOrder order) {
        publish(ProductionEventType.PRODUCTION_COMPLETED.name(), order.getOrderCode(),
            payload("orderCode", order.getOrderCode(), "quantity", order.getQuantityCompleted()));
    }

    public void publishOrderCancelled(ProductionOrder order) {
        publish(ProductionEventType.ORDER_CANCELLED.name(), order.getOrderCode(), payload("orderCode", order.getOrderCode()));
    }

    public void publishWorkStationCreated(WorkStation station) {
        publish(ProductionEventType.STATION_CREATED.name(), station.getStationCode(),
            payload("stationCode", station.getStationCode(), "type", station.getStationType()));
    }

    public void publishOrderAssignedToStation(WorkStation station, String orderCode) {
        publish(ProductionEventType.ORDER_ASSIGNED_TO_STATION.name(), orderCode,
            payload("stationCode", station.getStationCode(), "orderCode", orderCode));
    }

    private void publish(String eventType, String key, Map<String, Object> payload) {
        Map<String, Object> event = createEvent(eventType, payload);
        send(eventType, key, event);
    }

    private Map<String, Object> createEvent(String eventType, Map<String, Object> payload) {
        Map<String, Object> event = new LinkedHashMap<>();
        event.put("event", eventType);
        event.put("eventId", UUID.randomUUID().toString());
        event.put("timestamp", Instant.now().toString());
        event.putAll(payload);
        return event;
    }

    private void send(String eventType, String key, Map<String, Object> event) {
        try {
            String message = objectMapper.writeValueAsString(event);
            kafkaTemplate.send(EventType.PRODUCTION_EVENTS_TOPIC, key, message)
                .whenComplete((result, error) -> logSendResult(eventType, key, event, error));
        } catch (JsonProcessingException error) {
            throw new IllegalStateException("Failed to serialize production event: " + eventType, error);
        }
    }

    private void logSendResult(String eventType, String key, Map<String, Object> event, Throwable error) {
        if (error != null) {
            logger.error("Failed to publish production event: type={}, key={}, eventId={}",
                eventType, key, event.get("eventId"), error);
            return;
        }
        logger.info("Published production event: type={}, key={}, eventId={}",
            eventType, key, event.get("eventId"));
    }

    private Map<String, Object> payload(Object... entries) {
        Map<String, Object> payload = new LinkedHashMap<>();
        for (int i = 0; i < entries.length; i += 2) {
            if (entries[i + 1] != null) {
                payload.put((String) entries[i], entries[i + 1]);
            }
        }
        return payload;
    }
}
