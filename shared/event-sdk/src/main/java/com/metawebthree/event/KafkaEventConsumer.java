package com.metawebthree.event;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import lombok.extern.slf4j.Slf4j;
import org.springframework.kafka.annotation.KafkaListener;
import org.springframework.kafka.config.ConcurrentKafkaListenerContainerFactory;
import org.springframework.stereotype.Component;

import jakarta.annotation.PostConstruct;
import jakarta.annotation.PreDestroy;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Kafka implementation of EventConsumer.
 */
@Slf4j
@Component
public class KafkaEventConsumer implements EventConsumer {

    private final ObjectMapper objectMapper;
    private final Map<String, EventHandler<BaseEvent>> handlers = new HashMap<>();
    private final ExecutorService executor = Executors.newCachedThreadPool();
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
            executor.shutdown();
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
    @KafkaListener(topics = "${event.consumer.topics:order.created,inventory.reserved,payment.completed,shipment.created,inventory.released}", 
                   groupId = "${spring.kafka.consumer.group-id:meta-web-three}")
    public void consume(String message) {
        JsonNode node;
        try {
            node = objectMapper.readTree(message);
        } catch (JsonProcessingException e) {
            throw new EventDeserializationException("Invalid event JSON", e);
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
        if (handler != null) {
            executor.submit(() -> handler.handle(event));
        } else {
            log.debug("No handler registered for topic: {}", eventType.getTopic());
        }
    }

    /**
     * Get all registered topic patterns.
     */
    public String topicPattern() {
        return String.join(",", handlers.keySet());
    }
}