package com.metawebthree.warehouse.infrastructure.event;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.event.BaseEvent;
import com.metawebthree.event.EventType;
import com.metawebthree.event.domain.InboundOrderCompletedEvent;
import com.metawebthree.event.domain.InboundOrderCreatedEvent;
import com.metawebthree.event.domain.WarehouseCreatedEvent;
import com.metawebthree.event.domain.WarehouseStockInEvent;
import com.metawebthree.event.domain.WarehouseStockOutEvent;
import lombok.extern.slf4j.Slf4j;
import org.springframework.kafka.core.KafkaTemplate;
import org.springframework.kafka.support.SendResult;
import org.springframework.stereotype.Component;

import java.time.Instant;
import java.util.UUID;
import java.util.concurrent.CompletableFuture;

@Slf4j
@Component
public class WarehouseDomainEventPublisher {

    private final KafkaTemplate<String, String> kafkaTemplate;
    private final ObjectMapper objectMapper;

    public WarehouseDomainEventPublisher(KafkaTemplate<String, String> kafkaTemplate,
                                          ObjectMapper objectMapper) {
        this.kafkaTemplate = kafkaTemplate;
        this.objectMapper = objectMapper;
    }

    public void publishCreated(Long warehouseId, String warehouseCode, String name) {
        WarehouseCreatedEvent event = WarehouseCreatedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.WAREHOUSE_CREATED)
            .timestamp(Instant.now())
            .warehouseId(warehouseId)
            .warehouseCode(warehouseCode)
            .name(name)
            .build();
        publish(event, warehouseId == null ? null : warehouseId.toString());
    }

    public void publishStockIn(Long warehouseId, String skuCode, Integer quantity, String orderNo) {
        WarehouseStockInEvent event = WarehouseStockInEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.WAREHOUSE_STOCK_IN)
            .timestamp(Instant.now())
            .warehouseId(warehouseId)
            .skuCode(skuCode)
            .quantity(quantity)
            .orderNo(orderNo)
            .build();
        publish(event, inventoryKey(warehouseId, skuCode));
    }

    public void publishStockOut(Long warehouseId, String skuCode, Integer quantity, String orderNo) {
        WarehouseStockOutEvent event = WarehouseStockOutEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.WAREHOUSE_STOCK_OUT)
            .timestamp(Instant.now())
            .warehouseId(warehouseId)
            .skuCode(skuCode)
            .quantity(quantity)
            .orderNo(orderNo)
            .build();
        publish(event, warehouseId == null ? orderNo : warehouseId.toString());
    }

    public void publishInboundOrderCreated(String orderNo, Long warehouseId) {
        InboundOrderCreatedEvent event = InboundOrderCreatedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.INBOUND_ORDER_CREATED)
            .timestamp(Instant.now())
            .orderNo(orderNo)
            .warehouseId(warehouseId)
            .build();
        publish(event, orderNo);
    }

    public void publishInboundOrderCompleted(String orderNo) {
        InboundOrderCompletedEvent event = InboundOrderCompletedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.INBOUND_ORDER_COMPLETED)
            .timestamp(Instant.now())
            .orderNo(orderNo)
            .build();
        publish(event, orderNo);
    }

    private String inventoryKey(Long warehouseId, String skuCode) {
        if (warehouseId == null) return skuCode;
        return skuCode == null || skuCode.isBlank()
            ? warehouseId.toString()
            : warehouseId + ":" + skuCode;
    }

    private void publish(BaseEvent event, String aggregateKey) {
        String topic = event.getEventType().getTopic();
        String key = aggregateKey == null || aggregateKey.isBlank() ? event.getEventId() : aggregateKey;
        try {
            String message = objectMapper.writeValueAsString(event);
            CompletableFuture<SendResult<String, String>> future = kafkaTemplate.send(topic, key, message);
            future.whenComplete((result, error) -> logSendResult(topic, event, result, error));
        } catch (JsonProcessingException error) {
            throw new IllegalStateException("Failed to serialize warehouse event: " + topic, error);
        }
    }

    private void logSendResult(String topic, BaseEvent event,
                               SendResult<String, String> result, Throwable error) {
        if (error != null) {
            log.error("Failed to publish warehouse event: topic={}, eventId={}",
                topic, event.getEventId(), error);
            return;
        }
        log.debug("Warehouse event published: topic={}, eventId={}, partition={}, offset={}",
            topic, event.getEventId(), result.getRecordMetadata().partition(),
            result.getRecordMetadata().offset());
    }
}
