package com.metawebthree.event;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import lombok.extern.slf4j.Slf4j;
import org.springframework.kafka.annotation.DltHandler;
import org.springframework.kafka.annotation.KafkaListener;
import org.springframework.kafka.annotation.RetryableTopic;
import org.springframework.kafka.retrytopic.DltStrategy;
import org.springframework.retry.annotation.Backoff;
import org.springframework.kafka.support.KafkaHeaders;
import org.springframework.messaging.handler.annotation.Header;
import org.springframework.messaging.handler.annotation.Payload;

import jakarta.annotation.PostConstruct;
import jakarta.annotation.PreDestroy;

import java.util.HashMap;
import java.util.Map;

/**
 * Kafka implementation of EventConsumer.
 */
@Slf4j
public class KafkaEventConsumer implements EventConsumer {

    private final ObjectMapper objectMapper;
    private final Map<String, EventHandler<BaseEvent>> handlers = new HashMap<>();
    private boolean started = false;

    public KafkaEventConsumer(ObjectMapper objectMapper) {
        this.objectMapper = objectMapper;
    }

    @Override
    public <T extends BaseEvent> void subscribe(EventType eventType, EventHandler<T> handler) {
        Class<? extends BaseEvent> expected = eventType.getEventClass();
        EventHandler<BaseEvent> typedHandler = event -> {
            if (!expected.isInstance(event)) {
                throw new EventTypeMismatchException(expected, event.getClass(), eventType);
            }
            @SuppressWarnings("unchecked")
            T typedEvent = (T) expected.cast(event);
            handler.handle(typedEvent);
        };
        handlers.put(eventType.getTopic(), typedHandler);
    }

    @Override
    public void subscribeToTopic(String topic, EventHandler<BaseEvent> handler) {
        handlers.put(topic, handler);
    }

    @Override
    public void start() {
        if (!started) {
            started = true;
            log.info("Event consumer started, listening to {} topics", handlers.size());
        }
    }

    @Override
    public void stop() {
        if (started) {
            started = false;
            log.info("Event consumer stopped");
        }
    }

    @PostConstruct
    public void init() {
        start();
    }

    @PreDestroy
    public void shutdown() {
        stop();
    }

    /**
     * Kafka listener for all registered topics.
     * Uses pattern matching to listen to multiple topics.
     */
    @RetryableTopic(
            attempts = "3",
            backoff = @Backoff(delay = 1000, multiplier = 2.0),
            dltStrategy = DltStrategy.FAIL_ON_ERROR
    )
    @KafkaListener(topics = "${event.consumer.topics:order.created,inventory.reserved,payment.completed,shipment.created,inventory.released,invoice.created,invoice.issued,invoice.voided,invoice.red_flushed,settlement.created,settlement.completed,settlement.failed,settlement.reconciliation_completed,mes.work_order_completed,mes.task_completed,logistics.created,logistics.tracking_updated,logistics.dispatched,logistics.delivered,finance.account_created,finance.account_balance_changed,recommendation.generated,recommendation.behavior.recorded,recommendation.rule.created,recommendation.rule.activated,supplier.created,supplier.updated,supplier.assessment_changed,supplier.status_changed,warehouse.created,warehouse.stock_in,warehouse.stock_out,warehouse.inbound_created,warehouse.inbound_completed,procurement.created,procurement.approved,procurement.rejected,procurement.completed,procurement.cancelled,procurement.return.created,procurement.return.submitted,procurement.return.approved,procurement.return.rejected,procurement.return.shipped,procurement.return.confirmed,procurement.return.completed,procurement.return.cancelled,dom.order.created,dom.order.sourced,dom.order.fulfilled}",
                   groupId = "${spring.kafka.consumer.group-id:meta-web-three}")
    public void consume(String message) {
        JsonNode node;
        try {
            node = objectMapper.readTree(message);
        } catch (JsonProcessingException e) {
            throw new EventDeserializationException("Invalid event JSON", e);
        }

        if (node == null || !node.isObject()) {
            throw new EventDeserializationException("Event payload must be a JSON object");
        }

        JsonNode typeNode = node.get("eventType");
        if (typeNode == null || typeNode.isNull()) {
            throw new EventDeserializationException("Missing eventType in event message");
        }

        EventType eventType;
        try {
            eventType = EventType.valueOf(typeNode.asText());
        } catch (IllegalArgumentException e) {
            throw new EventDeserializationException("Unknown eventType: " + typeNode.asText(), e);
        }

        BaseEvent event;
        try {
            event = objectMapper.treeToValue(node, eventType.getEventClass());
        } catch (JsonProcessingException e) {
            throw new EventDeserializationException("Failed to deserialize event " + eventType, e);
        }

        EventHandler<BaseEvent> handler = handlers.get(eventType.getTopic());
        if (handler == null) {
            throw new IllegalStateException("No handler registered for topic: " + eventType.getTopic());
        }
        handler.handle(event);
    }

    @DltHandler
    public void handleDlt(
            @Payload String message,
            @Header(KafkaHeaders.RECEIVED_TOPIC) String topic,
            @Header(value = KafkaHeaders.EXCEPTION_MESSAGE, required = false) String exceptionMessage) {
        log.error("Event message exhausted retries and reached DLT: topic={}, error={}, payloadHash={}",
            topic, exceptionMessage, message == null ? 0 : message.hashCode());
    }

    /**
     * Get all registered topic patterns.
     */
    public String topicPattern() {
        return String.join(",", handlers.keySet());
    }
}