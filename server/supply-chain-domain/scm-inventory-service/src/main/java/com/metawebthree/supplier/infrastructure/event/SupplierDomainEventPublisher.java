package com.metawebthree.supplier.infrastructure.event;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.event.BaseEvent;
import com.metawebthree.event.EventType;
import com.metawebthree.event.domain.SupplierAssessmentChangedEvent;
import com.metawebthree.event.domain.SupplierCreatedEvent;
import com.metawebthree.event.domain.SupplierStatusChangedEvent;
import com.metawebthree.event.domain.SupplierUpdatedEvent;
import lombok.extern.slf4j.Slf4j;
import org.springframework.kafka.core.KafkaTemplate;
import org.springframework.kafka.support.SendResult;
import org.springframework.stereotype.Component;

import java.time.Instant;
import java.util.UUID;
import java.util.concurrent.CompletableFuture;

@Slf4j
@Component
public class SupplierDomainEventPublisher {

    private final KafkaTemplate<String, String> kafkaTemplate;
    private final ObjectMapper objectMapper;

    public SupplierDomainEventPublisher(KafkaTemplate<String, String> kafkaTemplate,
                                         ObjectMapper objectMapper) {
        this.kafkaTemplate = kafkaTemplate;
        this.objectMapper = objectMapper;
    }

    public void publishCreated(Long id, String supplierCode, String name) {
        SupplierCreatedEvent event = SupplierCreatedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.SUPPLIER_CREATED)
            .timestamp(Instant.now())
            .supplierId(id)
            .supplierCode(supplierCode)
            .name(name)
            .build();
        publish(event, id);
    }

    public void publishUpdated(Long id, String supplierCode) {
        SupplierUpdatedEvent event = SupplierUpdatedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.SUPPLIER_UPDATED)
            .timestamp(Instant.now())
            .supplierId(id)
            .supplierCode(supplierCode)
            .build();
        publish(event, id);
    }

    public void publishAssessmentChanged(Long id, String supplierCode, String level) {
        SupplierAssessmentChangedEvent event = SupplierAssessmentChangedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.SUPPLIER_ASSESSMENT_CHANGED)
            .timestamp(Instant.now())
            .supplierId(id)
            .supplierCode(supplierCode)
            .assessmentLevel(level)
            .build();
        publish(event, id);
    }

    public void publishStatusChanged(Long id, String supplierCode, String status) {
        SupplierStatusChangedEvent event = SupplierStatusChangedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.SUPPLIER_STATUS_CHANGED)
            .timestamp(Instant.now())
            .supplierId(id)
            .supplierCode(supplierCode)
            .status(status)
            .build();
        publish(event, id);
    }

    private void publish(BaseEvent event, Long aggregateId) {
        String topic = event.getEventType().getTopic();
        String key = aggregateId == null ? event.getEventId() : aggregateId.toString();
        try {
            String message = objectMapper.writeValueAsString(event);
            CompletableFuture<SendResult<String, String>> future = kafkaTemplate.send(topic, key, message);
            future.whenComplete((result, error) -> logSendResult(topic, event, result, error));
        } catch (JsonProcessingException error) {
            throw new IllegalStateException("Failed to serialize supplier event: " + topic, error);
        }
    }

    private void logSendResult(String topic, BaseEvent event,
                               SendResult<String, String> result, Throwable error) {
        if (error != null) {
            log.error("Failed to publish supplier event: topic={}, eventId={}",
                topic, event.getEventId(), error);
            return;
        }
        log.debug("Supplier event published: topic={}, eventId={}, partition={}, offset={}",
            topic, event.getEventId(), result.getRecordMetadata().partition(),
            result.getRecordMetadata().offset());
    }
}
