package com.metawebthree.common.event;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.kafka.core.KafkaTemplate;

import java.time.Instant;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.CompletableFuture;

@Slf4j
public class KafkaDomainEventPublisher implements DomainEventPublisher {

    private final KafkaTemplate<String, String> kafkaTemplate;
    private final ObjectMapper objectMapper;

    @Value("${event.kafka.topic.prefix:}")
    private String topicPrefix;

    public KafkaDomainEventPublisher(KafkaTemplate<String, String> kafkaTemplate,
                                      ObjectMapper objectMapper) {
        this.kafkaTemplate = kafkaTemplate;
        this.objectMapper = objectMapper;
    }

    @Override
    public void publish(String eventType, Map<String, Object> data) {
        String topic = topicPrefix + eventType;
        Map<String, Object> eventData = new LinkedHashMap<>(data);
        eventData.putIfAbsent("eventId", UUID.randomUUID().toString());
        eventData.putIfAbsent("eventType", eventType);
        eventData.putIfAbsent("timestamp", Instant.now().toString());
        try {
            String message = objectMapper.writeValueAsString(eventData);
            Object aggregateId = eventData.get("id");
            String key = aggregateId == null ? eventData.get("eventId").toString() : aggregateId.toString();
            CompletableFuture<?> future = kafkaTemplate.send(topic, key, message);
            future.whenComplete((result, ex) -> {
                if (ex != null) {
                    log.error("Failed to publish event: topic={}, key={}", topic, key, ex);
                } else {
                    log.debug("Event published: topic={}, key={}", topic, key);
                }
            });
        } catch (JsonProcessingException e) {
            throw new IllegalStateException("Failed to serialize event data: " + topic, e);
        }
    }
}