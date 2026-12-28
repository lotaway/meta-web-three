package com.metawebthree.procurement.infrastructure.event;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.event.BaseEvent;
import com.metawebthree.event.EventType;
import com.metawebthree.event.domain.ProcurementApprovedEvent;
import com.metawebthree.event.domain.ProcurementCancelledEvent;
import com.metawebthree.event.domain.ProcurementCompletedEvent;
import com.metawebthree.event.domain.ProcurementCreatedEvent;
import com.metawebthree.event.domain.ProcurementRejectedEvent;
import lombok.extern.slf4j.Slf4j;
import org.springframework.kafka.core.KafkaTemplate;
import org.springframework.kafka.support.SendResult;
import org.springframework.stereotype.Component;

import java.time.Instant;
import java.util.UUID;
import java.util.concurrent.CompletableFuture;

@Slf4j
@Component
public class ProcurementDomainEventPublisher {

    private final KafkaTemplate<String, String> kafkaTemplate;
    private final ObjectMapper objectMapper;

    public ProcurementDomainEventPublisher(KafkaTemplate<String, String> kafkaTemplate,
                                            ObjectMapper objectMapper) {
        this.kafkaTemplate = kafkaTemplate;
        this.objectMapper = objectMapper;
    }

    public void publishCreated(String orderNo, String supplierCode) {
        ProcurementCreatedEvent event = ProcurementCreatedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.PROCUREMENT_CREATED)
            .timestamp(Instant.now())
            .orderNo(orderNo)
            .supplierCode(supplierCode)
            .build();
        publish(event, orderNo);
    }

    public void publishApproved(String orderNo, String approver) {
        ProcurementApprovedEvent event = ProcurementApprovedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.PROCUREMENT_APPROVED)
            .timestamp(Instant.now())
            .orderNo(orderNo)
            .approver(approver)
            .build();
        publish(event, orderNo);
    }

    public void publishRejected(String orderNo, String reason) {
        ProcurementRejectedEvent event = ProcurementRejectedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.PROCUREMENT_REJECTED)
            .timestamp(Instant.now())
            .orderNo(orderNo)
            .reason(reason)
            .build();
        publish(event, orderNo);
    }

    public void publishCompleted(String orderNo) {
        ProcurementCompletedEvent event = ProcurementCompletedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.PROCUREMENT_COMPLETED)
            .timestamp(Instant.now())
            .orderNo(orderNo)
            .build();
        publish(event, orderNo);
    }

    public void publishCancelled(String orderNo) {
        ProcurementCancelledEvent event = ProcurementCancelledEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.PROCUREMENT_CANCELLED)
            .timestamp(Instant.now())
            .orderNo(orderNo)
            .build();
        publish(event, orderNo);
    }

    private void publish(BaseEvent event, String aggregateKey) {
        String topic = event.getEventType().getTopic();
        String key = aggregateKey == null || aggregateKey.isBlank() ? event.getEventId() : aggregateKey;
        try {
            String message = objectMapper.writeValueAsString(event);
            CompletableFuture<SendResult<String, String>> future = kafkaTemplate.send(topic, key, message);
            future.whenComplete((result, error) -> logSendResult(topic, event, result, error));
        } catch (JsonProcessingException error) {
            throw new IllegalStateException("Failed to serialize procurement event: " + topic, error);
        }
    }

    private void logSendResult(String topic, BaseEvent event,
                               SendResult<String, String> result, Throwable error) {
        if (error != null) {
            log.error("Failed to publish procurement event: topic={}, eventId={}",
                topic, event.getEventId(), error);
            return;
        }
        log.debug("Procurement event published: topic={}, eventId={}, partition={}, offset={}",
            topic, event.getEventId(), result.getRecordMetadata().partition(),
            result.getRecordMetadata().offset());
    }
}
