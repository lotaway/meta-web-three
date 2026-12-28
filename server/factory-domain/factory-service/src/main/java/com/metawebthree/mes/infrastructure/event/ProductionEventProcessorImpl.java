package com.metawebthree.mes.infrastructure.event;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.event.EventType;
import com.metawebthree.mes.application.event.ProductionEventProcessor;
import com.metawebthree.mes.domain.repository.WorkOrderRepository;
import com.metawebthree.mes.domain.service.MesDomainService;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.kafka.annotation.DltHandler;
import org.springframework.kafka.annotation.KafkaListener;
import org.springframework.kafka.annotation.RetryableTopic;
import org.springframework.kafka.retrytopic.DltStrategy;
import org.springframework.kafka.support.KafkaHeaders;
import org.springframework.messaging.handler.annotation.Header;
import org.springframework.messaging.handler.annotation.Payload;
import org.springframework.retry.annotation.Backoff;
import org.springframework.stereotype.Component;

import java.util.Map;
import java.util.Objects;

@Component
public class ProductionEventProcessorImpl implements ProductionEventProcessor {

    private static final Logger log = LoggerFactory.getLogger(ProductionEventProcessorImpl.class);
    private static final TypeReference<Map<String, Object>> EVENT_TYPE = new TypeReference<>() {};

    private final MesDomainService mesDomainService;
    private final WorkOrderRepository workOrderRepository;
    private final ObjectMapper objectMapper;

    public ProductionEventProcessorImpl(MesDomainService mesDomainService, WorkOrderRepository workOrderRepository, ObjectMapper objectMapper) {
        this.mesDomainService = mesDomainService;
        this.workOrderRepository = workOrderRepository;
        this.objectMapper = objectMapper;
    }

    @RetryableTopic(
        attempts = "3",
        backoff = @Backoff(delay = 1000, multiplier = 2.0),
        dltStrategy = DltStrategy.FAIL_ON_ERROR
    )
    @KafkaListener(topics = EventType.PRODUCTION_EVENTS_TOPIC, groupId = "mes-service")
    public void onProductionEvent(String message) {
        Map<String, Object> eventData;
        try {
            eventData = objectMapper.readValue(message, EVENT_TYPE);
        } catch (JsonProcessingException error) {
            throw new IllegalArgumentException("Invalid production event payload", error);
        }

        if (eventData == null) {
            throw new IllegalArgumentException("Production event payload must be a JSON object");
        }

        Object eventType = eventData.get("event");
        if (!(eventType instanceof String event) || event.isBlank()) {
            throw new IllegalArgumentException("Production event type is missing");
        }

        dispatchEvent(event, eventData);
    }

    private void dispatchEvent(String event, Map<String, Object> eventData) {
        if (EventType.ORDER_CREATED.name().equals(event)) {
            handleOrderCreated(eventData);
        } else if (EventType.ORDER_CANCELLED.name().equals(event)) {
            handleOrderCancelled(eventData);
        } else {
            log.info("Ignoring production event type: {}", event);
        }
    }

    @Override
    public void handleOrderCreated(Map<String, Object> eventData) {
        String orderCode = requireString(eventData, "orderCode");
        String productCode = requireString(eventData, "productCode");
        String workOrderNo = "WO-" + orderCode;
        var existing = workOrderRepository.findByWorkOrderNo(workOrderNo);
        if (existing.isPresent()) {
            if (!Objects.equals(existing.get().getProductCode(), productCode)) {
                throw new IllegalStateException("Existing MES work order does not match production event: " + orderCode);
            }
            log.info("MES work order already exists for production order: {}", orderCode);
            return;
        }

        mesDomainService.createWorkOrder(
            workOrderNo,
            productCode,
            "From ERP Order: " + orderCode,
            0, null, null
        );
        log.info("Auto-created MES work order from production order: {}", orderCode);
    }

    @Override
    public void handleOrderCancelled(Map<String, Object> eventData) {
        String orderCode = requireString(eventData, "orderCode");
        log.info("Production order cancelled: orderCode={}", orderCode);
    }

    @DltHandler
    public void handleDlt(
        @Payload String message,
        @Header(KafkaHeaders.RECEIVED_TOPIC) String topic,
        @Header(value = KafkaHeaders.EXCEPTION_MESSAGE, required = false) String exceptionMessage
    ) {
        log.error("Production event exhausted retries: topic={}, error={}, payloadHash={}, payloadLength={}",
            topic, exceptionMessage, message == null ? 0 : message.hashCode(), message == null ? 0 : message.length());
    }

    private String requireString(Map<String, Object> eventData, String field) {
        Object value = eventData.get(field);
        if (!(value instanceof String text) || text.isBlank()) {
            throw new IllegalArgumentException("Production event field is missing or invalid: " + field);
        }
        return text;
    }
}
