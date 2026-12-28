package com.metaweb.datasource.pipeline.consumer;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metaweb.datasource.pipeline.model.UserBehaviorEvent;
import com.metaweb.datasource.pipeline.service.EtlService;
import lombok.extern.slf4j.Slf4j;
import org.apache.kafka.clients.consumer.ConsumerRecord;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.kafka.annotation.KafkaListener;
import org.springframework.kafka.listener.BatchListenerFailedException;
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
        for (int index = 0; index < records.size(); index++) {
            ConsumerRecord<String, String> record = records.get(index);
            try {
                processSingleEvent(record);
            } catch (Exception error) {
                log.error("Failed user behavior event: topic={}, partition={}, offset={}",
                    record.topic(), record.partition(), record.offset(), error);
                throw new BatchListenerFailedException("Failed to process user behavior event", error, index);
            }
        }
        ack.acknowledge();
        log.info("Successfully processed {} user behavior events", records.size());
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
