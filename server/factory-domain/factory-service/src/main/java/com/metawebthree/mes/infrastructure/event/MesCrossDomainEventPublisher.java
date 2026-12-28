package com.metawebthree.mes.infrastructure.event;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.event.BaseEvent;
import com.metawebthree.event.EventType;
import com.metawebthree.event.domain.MesTaskCompletedEvent;
import com.metawebthree.event.domain.MesWorkOrderCompletedEvent;
import com.metawebthree.mes.application.event.CrossDomainEventPublisher;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.kafka.core.KafkaTemplate;
import org.springframework.kafka.support.SendResult;
import org.springframework.stereotype.Component;

import java.time.Instant;
import java.util.UUID;
import java.util.concurrent.CompletableFuture;

@Component
public class MesCrossDomainEventPublisher implements CrossDomainEventPublisher {

    private static final Logger log = LoggerFactory.getLogger(MesCrossDomainEventPublisher.class);

    private final KafkaTemplate<String, String> kafkaTemplate;
    private final ObjectMapper objectMapper;

    public MesCrossDomainEventPublisher(KafkaTemplate<String, String> kafkaTemplate,
                                         ObjectMapper objectMapper) {
        this.kafkaTemplate = kafkaTemplate;
        this.objectMapper = objectMapper;
    }

    @Override
    public void publishWorkOrderCompleted(Long workOrderId, String workOrderNo,
                                           String productCode, Integer quantity) {
        MesWorkOrderCompletedEvent event = MesWorkOrderCompletedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.MES_WORK_ORDER_COMPLETED)
            .timestamp(Instant.now())
            .workOrderId(workOrderId)
            .workOrderNo(workOrderNo)
            .productCode(productCode)
            .quantity(quantity)
            .build();
        publish(event.getEventType().getTopic(), eventKey(workOrderId, event), event);
    }

    @Override
    public void publishTaskCompleted(Long taskId, String taskNo, Long workOrderId,
                                      String workOrderNo, String productCode,
                                      Integer qualified, Integer defective) {
        MesTaskCompletedEvent event = MesTaskCompletedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.MES_TASK_COMPLETED)
            .timestamp(Instant.now())
            .workOrderId(workOrderId)
            .workOrderNo(workOrderNo)
            .productCode(productCode)
            .taskId(taskId)
            .taskNo(taskNo)
            .qualifiedQuantity(qualified)
            .defectiveQuantity(defective)
            .build();
        publish(event.getEventType().getTopic(), eventKey(taskId, event), event);
    }

    private String eventKey(Long aggregateId, BaseEvent event) {
        return aggregateId == null ? event.getEventId() : aggregateId.toString();
    }

    private void publish(String topic, String key, BaseEvent event) {
        try {
            String message = objectMapper.writeValueAsString(event);
            CompletableFuture<SendResult<String, String>> future = kafkaTemplate.send(topic, key, message);
            future.whenComplete((result, error) -> logSendResult(topic, event, result, error));
        } catch (JsonProcessingException error) {
            throw new IllegalStateException("Failed to serialize cross-domain event: " + topic, error);
        }
    }

    private void logSendResult(String topic, BaseEvent event,
                               SendResult<String, String> result, Throwable error) {
        if (error != null) {
            log.error("Failed to publish cross-domain event: topic={}, eventId={}",
                topic, event.getEventId(), error);
            return;
        }
        log.info("Published cross-domain event: topic={}, eventId={}, partition={}, offset={}",
            topic, event.getEventId(), result.getRecordMetadata().partition(),
            result.getRecordMetadata().offset());
    }
}
