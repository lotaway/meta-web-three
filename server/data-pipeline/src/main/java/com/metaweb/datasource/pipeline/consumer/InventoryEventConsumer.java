package com.metaweb.datasource.pipeline.consumer;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metaweb.datasource.pipeline.model.InventoryEvent;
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
public class InventoryEventConsumer {

    @Autowired
    private EtlService etlService;

    @Autowired
    private ObjectMapper objectMapper;

    @KafkaListener(
        topics = "${etl.topics.inventory}",
        containerFactory = "kafkaListenerContainerFactory"
    )
    public void consumeInventoryEvents(List<ConsumerRecord<String, String>> records, Acknowledgment ack) {
        log.info("Received {} inventory events", records.size());
        try {
            for (ConsumerRecord<String, String> record : records) {
                processSingleEvent(record);
            }
            ack.acknowledge();
            log.info("Successfully processed {} inventory events", records.size());
        } catch (Exception error) {
            log.error("Batch processing failed for inventory events", error);
            throw error;
        }
    }

    private void processSingleEvent(ConsumerRecord<String, String> record) {
        InventoryEvent event;
        try {
            event = objectMapper.readValue(record.value(), InventoryEvent.class);
        } catch (JsonProcessingException error) {
            throw invalidEvent(record, error);
        }
        if (event == null || event.getEventId() == null || event.getEventId().isBlank()
            || event.getEventType() == null || event.getEventType().isBlank()
            || event.getEventTime() == null) {
            throw invalidEvent(record, null);
        }
        etlService.processInventoryEvent(event);
    }

    private IllegalArgumentException invalidEvent(ConsumerRecord<String, String> record, Throwable cause) {
        return new IllegalArgumentException(
            "Invalid inventory event at partition " + record.partition() + " offset " + record.offset(),
            cause
        );
    }
}
