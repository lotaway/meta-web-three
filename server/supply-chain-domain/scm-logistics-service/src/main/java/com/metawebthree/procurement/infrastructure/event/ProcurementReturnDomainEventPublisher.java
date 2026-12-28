package com.metawebthree.procurement.infrastructure.event;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.event.BaseEvent;
import com.metawebthree.event.EventType;
import com.metawebthree.event.domain.ProcurementReturnApprovedEvent;
import com.metawebthree.event.domain.ProcurementReturnCancelledEvent;
import com.metawebthree.event.domain.ProcurementReturnCompletedEvent;
import com.metawebthree.event.domain.ProcurementReturnConfirmedEvent;
import com.metawebthree.event.domain.ProcurementReturnCreatedEvent;
import com.metawebthree.event.domain.ProcurementReturnRejectedEvent;
import com.metawebthree.event.domain.ProcurementReturnShippedEvent;
import com.metawebthree.event.domain.ProcurementReturnSubmittedEvent;
import lombok.extern.slf4j.Slf4j;
import org.springframework.kafka.core.KafkaTemplate;
import org.springframework.kafka.support.SendResult;
import org.springframework.stereotype.Component;

import java.time.Instant;
import java.util.UUID;
import java.util.concurrent.CompletableFuture;

@Slf4j
@Component
public class ProcurementReturnDomainEventPublisher {

    private final KafkaTemplate<String, String> kafkaTemplate;
    private final ObjectMapper objectMapper;

    public ProcurementReturnDomainEventPublisher(KafkaTemplate<String, String> kafkaTemplate,
                                                   ObjectMapper objectMapper) {
        this.kafkaTemplate = kafkaTemplate;
        this.objectMapper = objectMapper;
    }

    public void publishReturnOrderCreated(String returnNo, String sourceOrderNo) {
        ProcurementReturnCreatedEvent event = ProcurementReturnCreatedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.PROCUREMENT_RETURN_CREATED)
            .timestamp(Instant.now())
            .returnNo(returnNo)
            .sourceOrderNo(sourceOrderNo)
            .build();
        publish(event, returnNo);
    }

    public void publishReturnOrderSubmitted(String returnNo) {
        ProcurementReturnSubmittedEvent event = ProcurementReturnSubmittedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.PROCUREMENT_RETURN_SUBMITTED)
            .timestamp(Instant.now())
            .returnNo(returnNo)
            .build();
        publish(event, returnNo);
    }

    public void publishReturnOrderApproved(String returnNo) {
        ProcurementReturnApprovedEvent event = ProcurementReturnApprovedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.PROCUREMENT_RETURN_APPROVED)
            .timestamp(Instant.now())
            .returnNo(returnNo)
            .build();
        publish(event, returnNo);
    }

    public void publishReturnOrderRejected(String returnNo) {
        ProcurementReturnRejectedEvent event = ProcurementReturnRejectedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.PROCUREMENT_RETURN_REJECTED)
            .timestamp(Instant.now())
            .returnNo(returnNo)
            .build();
        publish(event, returnNo);
    }

    public void publishReturnOrderShipped(String returnNo, String logisticsCompany, String trackingNumber) {
        ProcurementReturnShippedEvent event = ProcurementReturnShippedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.PROCUREMENT_RETURN_SHIPPED)
            .timestamp(Instant.now())
            .returnNo(returnNo)
            .logisticsCompany(logisticsCompany)
            .trackingNumber(trackingNumber)
            .build();
        publish(event, returnNo);
    }

    public void publishReturnOrderConfirmed(String returnNo) {
        ProcurementReturnConfirmedEvent event = ProcurementReturnConfirmedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.PROCUREMENT_RETURN_CONFIRMED)
            .timestamp(Instant.now())
            .returnNo(returnNo)
            .build();
        publish(event, returnNo);
    }

    public void publishReturnOrderCompleted(String returnNo) {
        ProcurementReturnCompletedEvent event = ProcurementReturnCompletedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.PROCUREMENT_RETURN_COMPLETED)
            .timestamp(Instant.now())
            .returnNo(returnNo)
            .build();
        publish(event, returnNo);
    }

    public void publishReturnOrderCancelled(String returnNo) {
        ProcurementReturnCancelledEvent event = ProcurementReturnCancelledEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.PROCUREMENT_RETURN_CANCELLED)
            .timestamp(Instant.now())
            .returnNo(returnNo)
            .build();
        publish(event, returnNo);
    }

    private void publish(BaseEvent event, String aggregateKey) {
        String topic = event.getEventType().getTopic();
        String key = aggregateKey == null || aggregateKey.isBlank() ? event.getEventId() : aggregateKey;
        try {
            String message = objectMapper.writeValueAsString(event);
            CompletableFuture<SendResult<String, String>> future = kafkaTemplate.send(topic, key, message);
            future.whenComplete((result, error) -> logSendResult(topic, event, result, error));
        } catch (JsonProcessingException error) {
            throw new IllegalStateException("Failed to serialize procurement return event: " + topic, error);
        }
    }

    private void logSendResult(String topic, BaseEvent event,
                               SendResult<String, String> result, Throwable error) {
        if (error != null) {
            log.error("Failed to publish procurement return event: topic={}, eventId={}",
                topic, event.getEventId(), error);
            return;
        }
        log.debug("Procurement return event published: topic={}, eventId={}, partition={}, offset={}",
            topic, event.getEventId(), result.getRecordMetadata().partition(),
            result.getRecordMetadata().offset());
    }
}
