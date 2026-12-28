package com.metawebthree.logistics.infrastructure.event;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.event.BaseEvent;
import com.metawebthree.event.EventType;
import com.metawebthree.event.domain.LogisticsCreatedEvent;
import com.metawebthree.event.domain.LogisticsDeliveredEvent;
import com.metawebthree.event.domain.LogisticsDispatchedEvent;
import com.metawebthree.event.domain.LogisticsTrackingUpdatedEvent;
import lombok.extern.slf4j.Slf4j;
import org.springframework.kafka.core.KafkaTemplate;
import org.springframework.kafka.support.SendResult;
import org.springframework.stereotype.Component;

import java.math.BigDecimal;
import java.time.Instant;
import java.util.UUID;
import java.util.concurrent.CompletableFuture;

@Slf4j
@Component
public class LogisticsDomainEventPublisher {

    private final KafkaTemplate<String, String> kafkaTemplate;
    private final ObjectMapper objectMapper;

    public LogisticsDomainEventPublisher(KafkaTemplate<String, String> kafkaTemplate,
                                          ObjectMapper objectMapper) {
        this.kafkaTemplate = kafkaTemplate;
        this.objectMapper = objectMapper;
    }

    public void publishCreated(String trackingNo, String orderNo) {
        requireText(trackingNo, "trackingNo");
        requireText(orderNo, "orderNo");
        LogisticsCreatedEvent event = LogisticsCreatedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.LOGISTICS_CREATED)
            .timestamp(Instant.now())
            .trackingNo(trackingNo)
            .orderNo(orderNo)
            .build();
        publish(event);
    }

    public void publishTrackingUpdated(String trackingNo, String status, String location) {
        requireText(trackingNo, "trackingNo");
        requireText(status, "status");
        LogisticsTrackingUpdatedEvent event = LogisticsTrackingUpdatedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.LOGISTICS_TRACKING_UPDATED)
            .timestamp(Instant.now())
            .trackingNo(trackingNo)
            .status(status)
            .location(location)
            .build();
        publish(event);
    }

    public void publishDispatched(String trackingNo, String carrier, String carrierOrderNo) {
        requireText(trackingNo, "trackingNo");
        requireText(carrier, "carrier");
        requireText(carrierOrderNo, "carrierOrderNo");
        LogisticsDispatchedEvent event = LogisticsDispatchedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.LOGISTICS_DISPATCHED)
            .timestamp(Instant.now())
            .trackingNo(trackingNo)
            .carrier(carrier)
            .carrierOrderNo(carrierOrderNo)
            .build();
        publish(event);
    }

    public void publishDelivered(String trackingNo, Long carrierId, String carrierName,
                                 String orderNo, BigDecimal freight) {
        requireText(trackingNo, "trackingNo");
        requireText(orderNo, "orderNo");
        requireText(carrierName, "carrierName");
        if (carrierId == null) throw new IllegalArgumentException("carrierId is required");
        if (freight == null || freight.signum() < 0) {
            throw new IllegalArgumentException("freight must be zero or greater");
        }
        LogisticsDeliveredEvent event = LogisticsDeliveredEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.LOGISTICS_DELIVERED)
            .timestamp(Instant.now())
            .trackingNo(trackingNo)
            .orderNo(orderNo)
            .carrierId(carrierId)
            .carrierName(carrierName)
            .freight(freight)
            .build();
        publish(event);
    }

    private void publish(BaseEvent event) {
        String topic = event.getEventType().getTopic();
        String key = eventKey(event);
        try {
            String message = objectMapper.writeValueAsString(event);
            CompletableFuture<SendResult<String, String>> future = kafkaTemplate.send(topic, key, message);
            future.whenComplete((result, error) -> logSendResult(topic, event, result, error));
        } catch (JsonProcessingException error) {
            throw new IllegalStateException("Failed to serialize logistics event: " + topic, error);
        }
    }

    private String eventKey(BaseEvent event) {
        String key = null;
        if (event instanceof LogisticsCreatedEvent created) key = created.getTrackingNo();
        if (event instanceof LogisticsTrackingUpdatedEvent updated) key = updated.getTrackingNo();
        if (event instanceof LogisticsDispatchedEvent dispatched) key = dispatched.getTrackingNo();
        if (event instanceof LogisticsDeliveredEvent delivered) key = delivered.getTrackingNo();
        return key == null || key.isBlank() ? event.getEventId() : key;
    }

    private void requireText(String value, String field) {
        if (value == null || value.isBlank()) throw new IllegalArgumentException(field + " is required");
    }

    private void logSendResult(String topic, BaseEvent event,
                               SendResult<String, String> result, Throwable error) {
        if (error != null) {
            log.error("Failed to publish logistics event: topic={}, eventId={}",
                topic, event.getEventId(), error);
            return;
        }
        log.debug("Logistics event published: topic={}, eventId={}, partition={}, offset={}",
            topic, event.getEventId(), result.getRecordMetadata().partition(),
            result.getRecordMetadata().offset());
    }
}
