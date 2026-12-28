package com.metaweb.datasource.pipeline.consumer;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metaweb.datasource.pipeline.model.UserBehaviorEvent;
import com.metaweb.datasource.pipeline.service.EtlService;
import lombok.extern.slf4j.Slf4j;
import org.apache.kafka.clients.consumer.ConsumerRecord;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.kafka.annotation.KafkaListener;
import org.springframework.kafka.support.Acknowledgment;
import org.springframework.stereotype.Component;

import java.util.List;

@Slf4j
@Component
public class UserBehaviorEventConsumer {

    @Autowired
    private EtlService etlService;

    @Autowired
    private ObjectMapper objectMapper;

    @KafkaListener(
        topics = "${etl.topics.user-behavior}",
        containerFactory = "kafkaListenerContainerFactory"
    )
    public void consumeUserBehaviorEvents(List<ConsumerRecord<String, String>> records, Acknowledgment ack) {
        log.info("Received {} user behavior events", records.size());
        try {
            for (ConsumerRecord<String, String> record : records) {
                processSingleEvent(record);
            }
            ack.acknowledge();
            log.info("Successfully processed {} user behavior events", records.size());
        } catch (Exception error) {
            log.error("Batch processing failed for user behavior events", error);
            throw error;
        }
    }

    private void processSingleEvent(ConsumerRecord<String, String> record) {
        UserBehaviorEvent event;
        try {
            event = objectMapper.readValue(record.value(), UserBehaviorEvent.class);
        } catch (JsonProcessingException error) {
            throw invalidEvent(record, error);
        }
        if (event == null || event.getEventId() == null || event.getEventId().isBlank()
            || event.getEventType() == null || event.getEventType().isBlank()
            || event.getEventTime() == null) {
            throw invalidEvent(record, null);
        }
        etlService.processUserBehaviorEvent(event);
    }

    private IllegalArgumentException invalidEvent(ConsumerRecord<String, String> record, Throwable cause) {
        return new IllegalArgumentException(
            "Invalid user behavior event at partition " + record.partition() + " offset " + record.offset(),
            cause
        );
    }
}
